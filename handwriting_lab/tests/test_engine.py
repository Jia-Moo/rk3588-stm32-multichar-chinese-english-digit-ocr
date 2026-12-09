"""模型调用前的输入约束，以及多字检测裁剪的回归检查。"""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import ModelEngine, crop_and_align, sorted_boxes
from preprocessing import render_assigned_glyph, strokes_in_box, trajectory_features
from rooms import Room
from tests.fixtures import ZERO, line
from traj_onnx import OnnxTrajOnly


class EngineBoundaryTests(unittest.TestCase):
    def test_standalone_swin_prefers_fp32(self):
        class Swin:
            backend = "hybrid"
            predict_fp32 = Mock(return_value=([0], ["一"], [1.]))
            predict = Mock()

        engine = ModelEngine()
        engine.loaded["swin"] = Swin()
        result = engine.recognize("hanzi", "swin", [line(.2, .4, .8, .4, 20)])[0]
        self.assertEqual((result["text"], result["inference_backend"]), ("一", "cpu"))
        Swin.predict_fp32.assert_called_once()
        Swin.predict.assert_not_called()

    def test_density_release_selects_newest_and_can_fall_back(self):
        with TemporaryDirectory() as directory, patch("engine.MODELS", Path(directory)):
            first = Path(directory) / "traj_only_density_v1.pth"
            second = Path(directory) / "traj_only_density_v2.pth"
            engine = ModelEngine()
            engine.traj_density_override = None
            first.touch()
            self.assertEqual(engine._model_path("traj_only"), first)
            second.touch()
            self.assertEqual(engine._model_path("traj_only"), second)
            second.unlink()
            self.assertEqual(engine._model_path("traj_only"), first)

    def test_density_release_uses_all_points_up_to_768(self):
        engine = ModelEngine()
        candidate = Path("accepted-density.pth")
        engine.traj_density_override = str(candidate)
        engine.traj_density_checkpoint = candidate
        model = Mock(predict_with_traj=Mock(return_value=([0], ["一"], [1.])))
        engine.loaded["traj_only"] = model
        strokes = [line(.2, .2, .8, .8, 768)]
        result = engine.recognize("hanzi", "traj_only", strokes)[0]
        self.assertNotIn("error", result)
        self.assertNotIn("point_counts", result)
        expected, expected_mask, _ = trajectory_features(strokes)
        np.testing.assert_array_equal(model.predict_with_traj.call_args.args[1], expected)
        np.testing.assert_array_equal(model.predict_with_traj.call_args.args[2], expected_mask)

        strokes = [line(.2, .2, .8, .2, 500) + line(.8, .2, .8, .6, 401)[1:],
                   line(.4, .7, .6, .7, 200)]
        over = engine.recognize("hanzi", "traj_only", strokes)[0]
        self.assertNotIn("error", over)
        self.assertEqual(over["point_counts"], {"collected": 1100, "used": 768})
        reduced, mask = model.predict_with_traj.call_args.args[1:3]
        self.assertEqual(mask.shape, (768,))
        self.assertEqual(int(mask.sum()), 768)
        original, _, _ = trajectory_features(strokes, max_len=1100)
        for flag in (5, 6):
            np.testing.assert_array_equal(reduced[reduced[:, flag] == 1, :2], original[original[:, flag] == 1, :2])
        self.assertTrue(np.any(np.all(reduced[:, :2] == original[499, :2], axis=1)))

    def test_density_multi_only_compresses_the_glyph_above_768(self):
        engine = ModelEngine()
        candidate = Path("accepted-density.pth")
        engine.traj_density_override = str(candidate)
        engine.traj_density_checkpoint = candidate
        model = Mock(predict_with_traj=Mock(return_value=([0], ["一"], [1.])))
        engine.loaded["traj_only"] = model
        image = np.zeros((128, 128), dtype=np.uint8)
        regions = [([0, 0, 20, 20], image, "", [line(.2, .2, .8, .8, n)]) for n in (769, 768)]
        output = engine._multi("traj_only", (regions, "", ""))
        self.assertEqual(output["text"], "一一")
        self.assertEqual(output["items"][0]["point_counts"], {"collected": 769, "used": 768})
        self.assertNotIn("point_counts", output["items"][1])
        self.assertEqual([int(call.args[2].sum()) for call in model.predict_with_traj.call_args_list], [768, 768])

    def test_empty_input_rejected_before_loading_a_model(self):
        engine = ModelEngine()
        with self.assertRaises(ValueError):
            engine.recognize("hanzi", "swin", [])
        self.assertEqual(engine.loaded, {})

    def test_model_from_another_task_is_rejected(self):
        engine = ModelEngine()
        with self.assertRaises(ValueError):
            engine.recognize("digit", "swin", ZERO)
        self.assertEqual(engine.loaded, {})

    def test_registry_contains_all_formal_models(self):
        registry = ModelEngine().registry()
        self.assertEqual({item["id"] for item in registry},
                         {"knn", "perceptron", "fnn", "emnist", "resnet18", "vit",
                          "swin", "strokeformer", "traj_only", "yolo_resnet18", "yolo_vit",
                          "yolo_swin", "yolo_strokeformer", "yolo_traj_only"})

    def test_compare_limits_only_traj_only_input(self):
        engine = ModelEngine()
        engine.traj_density_override = "legacy"
        result = ([0], ["一"], [1.0])
        for model_id in ("resnet18", "vit", "swin", "strokeformer", "traj_only"):
            engine.loaded[model_id] = Mock(predict=Mock(return_value=result),
                                           predict_with_traj=Mock(return_value=result))
        outputs = engine.recognize("hanzi", "traj_only", [line(.2, .2, .8, .8, 97)], compare=True)
        self.assertFalse(any("error" in output for output in outputs))
        for model_id, expected in (("traj_only", 64), ("strokeformer", 97)):
            args = engine.loaded[model_id].predict_with_traj.call_args.args
            self.assertEqual(int(args[2].sum()), expected)
        for model_id in ("resnet18", "vit", "swin"):
            engine.loaded[model_id].predict.assert_called_once()
            engine.loaded[model_id].predict_with_traj.assert_not_called()


class TrajectoryOnnxTests(unittest.TestCase):
    def test_preserves_mask_positions_while_trimming_padding(self):
        runner = OnnxTrajOnly.__new__(OnnxTrajOnly)
        logits = np.zeros((1, 7356), dtype=np.float32)
        logits[0, 4] = 2.
        runner.session = Mock()
        runner.session.run.return_value = [logits]
        runner.labels = {4: "四"}
        features = np.zeros((768, 8), dtype=np.float32)
        mask = np.zeros(768, dtype=bool)
        mask[[0, 2]] = True

        ids, chars, _ = runner.predict_with_traj(None, features, mask, top_k=1)

        self.assertEqual((ids, chars), ([4], ["四"]))
        inputs = runner.session.run.call_args.args[1]
        self.assertEqual(inputs["sequence"].shape, (1, 3, 8))
        np.testing.assert_array_equal(inputs["mask"], [[True, False, True]])


class MultiCharacterTests(unittest.TestCase):
    def test_multi_swin_skips_traj_only_for_an_unambiguous_glyph(self):
        engine = ModelEngine()
        engine.loaded["swin"] = Mock(predict=Mock(return_value=([0], ["一"], [1.])))
        image = np.zeros((128, 128), dtype=np.uint8)
        strokes = [line(.2, .4, .4, .4, 20)]
        region = ([110, 65, 270, 140], image, "", None)
        with (patch.object(engine, "_detect_multi", return_value=([region], "", "")),
              patch.object(engine, "_load", wraps=engine._load) as load):
            result = engine.recognize("multi", "yolo_swin", strokes)[0]
        self.assertEqual(result["text"], "一")
        self.assertEqual([call.args[0] for call in load.call_args_list], ["swin"])

    def test_multi_can_select_original_yolo_with_original_detection_options(self):
        engine = ModelEngine()
        engine.loaded["yolo"] = Mock(predict=Mock(return_value=[Mock(boxes=[])]))
        engine.loaded["yolo_dense"] = Mock()
        result = engine.recognize("multi", "yolo_swin", [line(.1, .2, .9, .3, 20)], detector_id="yolo")[0]
        self.assertEqual(result["detector_id"], "yolo")
        self.assertEqual(result["items"], [])
        engine.loaded["yolo_dense"].predict.assert_not_called()
        engine.loaded["yolo"].predict.assert_called_once()
        options = engine.loaded["yolo"].predict.call_args.kwargs
        self.assertEqual(options["conf"], .30)
        self.assertNotIn("iou", options)
        self.assertNotIn("end2end", options)

    def test_trajectory_clipping_keeps_separate_visits_in_original_order(self):
        stroke = [{"x": x / 639, "y": y / 255} for x, y in [(15, 10), (30, 10), (30, 20), (15, 20)]]
        parts = strokes_in_box([stroke], [10, 0, 20, 30], (256, 640))
        self.assertEqual(len(parts), 2)
        np.testing.assert_allclose([[(p["x"] * 639, p["y"] * 639) for p in part] for part in parts],
                                   [[(15, 10), (20, 10)], [(20, 20), (15, 20)]])

    def test_multi_compare_reuses_dense_detector_and_stroke_assignment(self):
        engine = ModelEngine()
        engine.traj_density_override = "legacy"
        results = ([0], ["一"], [1.0])
        classifiers = ("resnet18", "vit", "swin", "strokeformer", "traj_only")
        for key in classifiers:
            engine.loaded[key] = Mock(predict=Mock(return_value=results),
                                      predict_with_traj=Mock(return_value=results))
        engine.loaded["yolo"] = Mock()
        dense_boxes = [Mock(xyxy=[Mock()], conf=[.9]) for _ in range(2)]
        dense_boxes[0].xyxy[0].cpu.return_value.tolist.return_value = [80, 32, 250, 170]
        dense_boxes[1].xyxy[0].cpu.return_value.tolist.return_value = [390, 32, 570, 170]
        engine.loaded["yolo_dense"] = Mock(predict=Mock(return_value=[Mock(boxes=dense_boxes)]))
        room = Room("multi-test")
        room.edit("writer", {"type": "config", "mode": "multi", "model": "yolo_traj_only"})
        strokes = [line(.2, .2, .3, .6, 100), line(.7, .2, .8, .6, 20)]
        with patch.object(engine, "_multi_trajectory", wraps=engine._multi_trajectory) as split:
            outputs = engine.recognize(room.mode, room.model, strokes, compare=True)
        self.assertEqual({r["model_id"] for r in outputs}, {f"yolo_{key}" for key in classifiers})
        self.assertTrue(all(r["text"] == "一一" for r in outputs), outputs)
        self.assertTrue(all(r["items"][0]["bbox"][0] == 80 and r["detector_id"] == "yolo_dense" for r in outputs))
        self.assertTrue(all(r["trajectory_separation"] == {"threshold": .96, "cuts": []} for r in outputs))
        split.assert_called_once()
        engine.loaded["yolo"].predict.assert_not_called()
        engine.loaded["yolo_dense"].predict.assert_called_once()
        dense = engine.loaded["yolo_dense"].predict.call_args.kwargs
        self.assertEqual((dense["conf"], dense["iou"], dense["end2end"]), (.55, .75, False))
        for key in classifiers[:3]:
            self.assertEqual(engine.loaded[key].predict.call_count, 2)
        for key, expected in (("strokeformer", [100, 20]), ("traj_only", [64, 20])):
            calls = engine.loaded[key].predict_with_traj.call_args_list
            self.assertEqual([int(call.args[2].sum()) for call in calls], expected)

    def test_multi_traj_only_passes_cut_ink_instead_of_crop_ink(self):
        engine = ModelEngine()
        engine.traj_density_override = "legacy"
        engine.loaded["traj_only"] = object()
        engine.loaded["traj_bridge_cut"] = object()
        image = np.zeros((128, 128), dtype=np.uint8)
        regions = [([50, 30, 230, 180], image, "", None), ([270, 30, 455, 180], image, "", None)]
        engine._detect_multi = Mock(return_value=(regions, "", ""))
        engine._hanzi_candidates = Mock(return_value=([{"char": "一", "score": 1.}], None))
        strokes = [[{"x": x / 639, "y": y / 255} for x, y in [(70, 70), (200, 70), (300, 70), (420, 70)]]]
        with patch("vendor.bridge_cut_model.predict_windows", return_value=[(0, 0, (0, 1, 130., 230., .98))]) as cut:
            output = engine.recognize("multi", "yolo_traj_only", strokes)[0]
        self.assertEqual(engine._detect_multi.call_args.args[1], False)
        self.assertEqual(engine._detect_multi.call_args.kwargs["detector_id"], "yolo_dense")
        self.assertEqual(cut.call_args.kwargs["floor"], .96)
        self.assertEqual(output["trajectory_separation"]["cuts"],
                         [{"stroke": 0, "owner": 0, "neighbor": 1, "start": 130., "end": 230.}])
        left, right = [call.args[3] for call in engine._hanzi_candidates.call_args_list]
        np.testing.assert_allclose([point["x"] * 639 for point in left[0]], [70, 200])
        np.testing.assert_allclose([point["x"] * 639 for point in right[0]], [300, 420])

    def test_multi_image_and_strokeformer_use_the_same_clean_glyph(self):
        engine = ModelEngine()
        glyph = [[{"x": x / 639, "y": 70 / 639} for x in (70, 200)]]
        empty = np.zeros((128, 128), dtype=np.uint8)
        box = [50, 30, 230, 180]
        regions = [(box, empty, "", None), ([270, 30, 455, 180], empty, "", None)]
        engine._detect_multi = Mock(return_value=(regions, "", ""))
        engine._multi_trajectory = Mock(return_value=([glyph, []], [], {"threshold": .96, "cuts": []}))
        engine.traj_density_override = "legacy"
        engine.loaded["traj_only"] = object()
        result = ([0], ["一"], [1.])
        engine.loaded["resnet18"] = Mock(predict=Mock(return_value=result))
        engine.loaded["strokeformer"] = Mock(predict_with_traj=Mock(return_value=result))

        for model_id in ("resnet18", "strokeformer"):
            output = engine.recognize("multi", f"yolo_{model_id}", [line(.1, .2, .9, .3, 20)])[0]
            self.assertEqual(output["text"], "一□")
        image_call = engine.loaded["resnet18"].predict
        dual_call = engine.loaded["strokeformer"].predict_with_traj
        image_call.assert_called_once()
        dual_call.assert_called_once()
        image, features, mask = dual_call.call_args.args
        np.testing.assert_array_equal(image_call.call_args.args[0], image)
        np.testing.assert_array_equal(image, crop_and_align(render_assigned_glyph(glyph), box))
        self.assertTrue(image.any())
        expected, expected_mask, _ = trajectory_features(glyph)
        np.testing.assert_array_equal(features, expected)
        np.testing.assert_array_equal(mask, expected_mask)

    def test_detection_reading_order_and_limit(self):
        boxes = [[x, 10, x + 20, 90, 0.9] for x in [400, 100, 550, 250, 50, 350, 450, 500]]
        ordered = sorted_boxes(boxes)
        self.assertEqual(len(ordered), 6)
        self.assertEqual([box[0] for box in ordered], [50, 100, 250, 350, 400, 450])

    def test_crop_uses_y2_instead_of_x2(self):
        # 原程序一处调试裁剪把y2写成x2；此字形仅位于y=120之后。
        image = np.zeros((200, 200), dtype=np.uint8)
        image[120:170, 20:45] = 255
        crop = crop_and_align(image, [10, 100, 60, 180, .9], margin=0)
        self.assertEqual(crop.shape, (128, 128))
        self.assertGreater(int(crop.sum()), 0)
        ys, xs = np.where(crop > 100)
        self.assertGreater(ys.max() - ys.min(), xs.max() - xs.min())

    def test_box_padding_is_clipped_to_image(self):
        image = np.zeros((80, 100), dtype=np.uint8)
        image[0:30, 0:20] = 255
        crop = crop_and_align(image, [0, 0, 25, 35, .9])
        self.assertEqual(crop.shape, (128, 128))
        self.assertTrue(np.isfinite(crop).all())
        self.assertGreater(int(crop.sum()), 0)

    def test_empty_box_is_rejected(self):
        with self.assertRaises(ValueError):
            crop_and_align(np.zeros((100, 100), dtype=np.uint8), [30, 30, 30, 40])


if __name__ == "__main__":
    unittest.main()
