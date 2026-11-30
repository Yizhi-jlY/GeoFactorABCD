import unittest,tempfile,copy
from pathlib import Path
import numpy as np
from PIL import Image
from geofactor.sketch.synthetic import make_scene
from geofactor.sketch.contract import validate,pixel_to_unit,unit_to_pixel
from geofactor.sketch.render import layer,composite,preserve_metrics,svg
from geofactor.sketch.metrics import evaluate, renderer_reference
from geofactor.sketch.compile import assemble,factors
from geofactor.sketch.predict import predict_view
from geofactor.providers.qwen import MockVL
from geofactor.sketch.raster_decode import decode_rgba
from geofactor.sketch.consistency import triangulate,project,multiview_residual
from geofactor.sketch.reward import reward
class TestSketch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.root=Path(cls.tmp.name)/"scene";cls.scene,cls.docs=make_scene(cls.root)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_pixel_roundtrip(self):
        self.assertLess(np.linalg.norm(np.array(unit_to_pixel(pixel_to_unit([100.,200.],640,480),640,480))-[100.,200.]),.5)
    def test_render_exact(self):
        d=self.docs[0];l=layer(d)
        with Image.open(self.root/"v0.png") as raw:im=raw.copy()
        m=preserve_metrics(im,composite(im,l),np.asarray(l)[:,:,3]>0)
        self.assertEqual(m["off_mark_mae"],0.);self.assertEqual(m["off_mark_changed_fraction"],0.);self.assertIn("viewBox",svg(d))
    def test_semantic_and_occlusion(self):
        d=copy.deepcopy(self.docs[0]);d["objects"][0]["points"][0].update(visibility="unknown",xy=[1,1])
        with self.assertRaises(ValueError):validate(d)
        d=copy.deepcopy(self.docs[0]);e=d["objects"][0]["edges"][0];e["axis"]="width" if e["axis"]!="width" else "length"
        with self.assertRaises(ValueError):validate(d)
    def test_metrics_and_abstention(self):
        d=self.docs[0];self.assertEqual(evaluate(d,d)["pck_recall_all_gt"],1.)
        empty=copy.deepcopy(d);empty["objects"]=[]
        self.assertEqual(evaluate(empty,d)["pck_recall_all_gt"],0.)
        self.assertGreater(reward(d,d,split="train")[0],reward(empty,d,split="train")[0])
        with self.assertRaises(ValueError):reward(d,d,split="test")
    def test_renderer_reference_uses_track_ids(self):
        points = [{"corner": 0, "visible": True, "xy": [20, 30]},
                  {"corner": 1, "visible": True, "xy": [20, 40]}]
        world = {"id": "o2", "points": points, "edges": [{"corners": [0, 1], "visible": True}]}
        raw = {"objects": [{"id": "t0"}], "gt": [{"id": "t0", "gt_id": "o2"}],
               "gt_views": {"v0": {"size": [640, 480], "objects": [world]}}}
        doc = renderer_reference(raw, "v0")
        self.assertEqual(doc["objects"][0]["id"], "t0")
        self.assertEqual(evaluate(doc, doc)["pck_recall_all_gt"], 1.0)
        self.assertEqual(evaluate(doc, doc)["edge_n_gt"], 1)

    def test_prediction_rejects_out_of_canvas_coordinates(self):
        doc = copy.deepcopy(self.docs[0])
        doc["objects"][0]["points"][0].update(visibility="visible", xy=[doc["width"], 0])
        model = MockVL(responses=[doc])
        with self.assertRaisesRegex(ValueError, "visible point coordinate"):
            predict_view(model, self.root / "v0.png", "v0", max_attempts=1)
    def test_factors_and_guard(self):
        docs=self.docs[:2];s=assemble(self.scene,docs,self.root)
        fs=[f for f in s["factors"] if f["id"].startswith("D:")]
        self.assertTrue(fs);self.assertTrue(all(f["source_class"]=="proposal" and f["kind"]=="pixel" for f in fs))
        with Image.open(self.root/"v0.png") as im:lines=factors(docs[0],im,mode="lines")
        self.assertTrue(lines);self.assertTrue(all(f["kind"]=="line" for f in lines))
        with self.assertRaises(ValueError):assemble(self.scene,[self.docs[2]],self.root)
        self.assertEqual([f for f in s["factors"] if f["role"] in ("guard","test")],[f for f in self.scene["factors"] if f["role"] in ("guard","test")])
    def test_raster_decode(self):
        im=Image.new("RGBA",(100,100))
        from PIL import ImageDraw
        ImageDraw.Draw(im).line([(10,20),(80,20)],fill=(255,70,70,255),width=3)
        segs=decode_rgba(im);self.assertEqual(len(segs),1);self.assertIsNone(segs[0]["identity"]);self.assertEqual(segs[0]["axis"],"length")
        with self.assertRaises(ValueError):decode_rgba(im.convert("RGB"))
    def test_triangulation(self):
        P=np.array([[[1,0,0,0],[0,1,0,0],[0,0,1,0]],[[1,0,0,-1],[0,1,0,0],[0,0,1,0]]],float)
        X=np.array([.2,.3,4.]);u=project(P,X)
        np.testing.assert_allclose(triangulate(u,P),X,atol=1e-8)
        self.assertLess(multiview_residual(u,P),1e-8)
        self.assertIsNone(triangulate(u[:1],P[:1]));self.assertIsNone(triangulate(np.repeat(u[:1],2,axis=0),np.repeat(P[:1],2,axis=0)))
    def test_gt_layer_metrics(self):
        from geofactor.sketch.layer_metrics import alpha_metrics
        g=layer(self.docs[0]);empty=Image.new("RGBA",g.size)
        self.assertEqual(alpha_metrics(g,g)["gt_alpha_iou"],1.)
        self.assertEqual(alpha_metrics(empty,g)["stroke_recall_tol"],0.)
        self.assertEqual(alpha_metrics(empty,g)["gt_alpha_iou"],0.)
