from pathlib import Path
import sys,unittest,csv,subprocess,tempfile
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'experiments/small_sample_heads'))
from lu_swdnet import LUSWDNet
from lu_swdnet.heads import fit_head,predict_head
from train import setup,eval_weights

class Contracts(unittest.TestCase):
    def test_old_checkpoint_compatibility(self):
        p=ROOT.parent/'研究归档_20261213/models'
        sys.path.insert(0,str(p))
        from saw_prnet import SAWPRNet
        old=SAWPRNet();new=LUSWDNet()
        torch.manual_seed(5);x=torch.randn(19,145)
        new.load_state_dict(old.state_dict(),strict=True)
        torch.testing.assert_close(new(x),old(x),rtol=0,atol=0)
        self.assertEqual(new(torch.zeros(1,145)).item(),0)

    def test_head_mean_and_duplicate_weights(self):
        rng=np.random.default_rng(1);x=rng.normal(size=(12,8));y=rng.normal(size=12);w=np.ones(12)
        a=fit_head(x,y,w,.01)
        b=fit_head(np.repeat(x,5,axis=0),np.repeat(y,5),np.repeat(w/5,5),.01)
        np.testing.assert_allclose(predict_head(a,x),predict_head(b,x),atol=1e-12)
        mean,sd=predict_head(a,x,.3)
        np.testing.assert_array_equal(mean,predict_head(a,x))
        self.assertTrue(np.all(sd>0))

    def test_holdout_labels_do_not_enter_preprocessing(self):
        with np.load(ROOT/'data/acoustic_features.npz') as d:
            data={k:d[k].copy() for k in d.files}
        a=setup(data,[1,2,3],'both')
        changed={k:v.copy() for k,v in data.items()}
        changed['h'][np.isin(data['fold'],[4,5])]+=40
        b=setup(changed,[1,2,3],'both')
        np.testing.assert_array_equal(a[0],b[0])
        np.testing.assert_array_equal(a[2],b[2])
        np.testing.assert_array_equal(a[1][a[3]],b[1][b[3]])
        self.assertEqual(len(np.unique(data['h'][a[3]])),12)
        self.assertAlmostEqual(a[4].sum(),12)
        self.assertFalse(np.any(np.isin(data['fold'][a[3]],[4,5])))

    def test_prediction_cli_reproduces_record(self):
        checkpoint=ROOT/'outputs/small_sample_heads/fold1_seed42'
        if not checkpoint.exists(): self.skipTest('Run the full experiment first')
        source=ROOT.parent/'研究归档_20261213/models/input'
        with (source/'design.csv').open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f))
        index=next(i for i,r in enumerate(rows) if r['condition']=='nominal' and int(r['fold'])==1)
        with np.load(source/'waves.npz') as d: wave=d['x'][index:index+1]
        with (checkpoint/'predictions.csv').open(encoding='utf-8-sig',newline='') as f:
            expected=next(r for r in csv.DictReader(f) if int(r['record_id'])==index)
        with tempfile.TemporaryDirectory() as directory:
            inp=Path(directory)/'input.npz';out=Path(directory)/'output.csv'
            np.savez(inp,x=wave,peak_MHz=np.array([float(rows[index]['peak_MHz'])]),window_ns=120)
            subprocess.run([sys.executable,str(ROOT/'experiments/small_sample_heads/predict.py'),
                '--checkpoint',str(checkpoint),'--input',str(inp),'--output',str(out)],check=True,capture_output=True)
            with out.open(encoding='utf-8-sig',newline='') as f: actual=next(csv.DictReader(f))
        for got,want in [('linear_um','original'),('bayesian_um','bayesian'),('lower95_um','lower95_um'),('upper95_um','upper95_um')]:
            self.assertAlmostEqual(float(actual[got]),float(expected[want]),places=6)

if __name__=='__main__': unittest.main()

