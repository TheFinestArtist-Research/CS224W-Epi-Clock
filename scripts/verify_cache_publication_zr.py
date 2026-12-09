"""Exercise competing cache publishers using separate Windows processes."""
import sys,tempfile,multiprocessing,hashlib
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).parent))
from ri_continuous_zr import install_once


def publish(path,value,barrier):
    """Publish different payloads simultaneously to test atomic first-writer ownership."""
    barrier.wait(timeout=60)
    install_once(dict(value=value,tensor=torch.full((1000,1000),value)),Path(path))


def main():
    """Verify complete cache visibility and that later publishers cannot overwrite it."""
    ctx=multiprocessing.get_context('spawn')
    with tempfile.TemporaryDirectory(prefix='ri-cache-race-') as tmp:
        path=Path(tmp)/'prepared.pt'
        barrier=ctx.Barrier(2)
        workers=[ctx.Process(target=publish,args=(str(path),value,barrier)) for value in [1,2]]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=60)
            assert worker.exitcode==0
        result=torch.load(path,weights_only=True)
        assert result['value'] in [1,2]
        assert torch.all(result['tensor']==result['value'])
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        install_once(dict(value=3),path)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
        assert not list(Path(tmp).glob('*.tmp'))
        print('Concurrent immutable cache publication PASS',flush=True)


if __name__=='__main__':
    main()
