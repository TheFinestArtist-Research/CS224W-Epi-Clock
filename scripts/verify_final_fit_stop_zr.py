"""Ensure a graceful stop during the final fit never publishes an incomplete unit."""
import sys,tempfile
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
import ri16_rotations_zr as rotations
import ri18b_embeddings_zr as embedded
import ri21_zr as panels
import ri_graph_zr as graphs


def main():
    """Inject a stop instead of the third fit completing, before any inference is legal."""
    old_fit,old_factory=runner.fit_candidate,runner.make_model
    for kind in ['rotation','embedding','panel','graph']:
        with tempfile.TemporaryDirectory(prefix='ri-final-stop-') as tmp:
            root=Path(tmp)
            unit=root/'s0_f0'
            unit.mkdir()
            stop=root/'STOP'
            c={'x_fit':torch.randn(32,12)}
            torch.save(c,unit/'prepared.pt')
            torch.save({'pooled2000':c},unit/'ri21_prepared.pt')
            torch.save({'real':torch.empty((2,0),dtype=torch.long)},unit/'graphs_ri03.pt')
            (unit/'RI16_rotation_2').mkdir()
            calls=[]
            def fake_fit(cache,cfg,directory,seed,epochs,stop_path):
                """Complete two repetitions, then stop before the third completion marker."""
                directory.mkdir(parents=True,exist_ok=True)
                calls.append(str(directory))
                if len(calls)==3:
                    stop.touch()
                else:
                    (directory/'done.pt').touch()
            runner.fit_candidate=fake_fit
            cfg=dict(id='test',family='TabM',kind='tabm',embedding='ple8',width=16,k=8,lr=.001,wd=.0001,loss='mse')
            if kind=='rotation':
                assert rotations.fit_rotation(unit,2,c,[cfg],stop) is None
                assert not (unit/'RI16_rotation_2'/'selection.json').exists()
            elif kind=='embedding':
                embedded.run_unit(unit,[cfg],stop)
                assert not (unit/'ri18b_results.json').exists()
            elif kind=='panel':
                panels.train(unit,stop)
                assert not (unit/'ri21_results.json').exists()
            else:
                graphs.run_unit(unit,stop)
                assert not (unit/'graph_results.json').exists()
            assert len(calls)==3
            print(kind+' final-fit stop guard PASS',flush=True)
            runner.make_model=old_factory
    runner.fit_candidate=old_fit


if __name__=='__main__':
    main()
