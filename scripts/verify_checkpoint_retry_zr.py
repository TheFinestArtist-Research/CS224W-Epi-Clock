"""Verify bounded checkpoint retries, previous-file integrity and real Windows locks."""
import ctypes,hashlib,os,sys,tempfile,threading
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner


def main():
    """Exercise successful retries, permanent failure and a held destination handle."""
    with tempfile.TemporaryDirectory(prefix='ri-checkpoint-retry-') as directory:
        path=Path(directory)/'last.pt'
        runner.atomic({'value':torch.tensor([1])},path)
        replace=runner.os.replace
        sleep=runner.time.sleep
        calls=[]
        def transient(src,dst):
            """Reject three replacements before allowing the atomic publication."""
            calls.append(1)
            if len(calls)<=3:
                raise PermissionError('synthetic destination lock')
            return replace(src,dst)
        runner.os.replace=transient
        runner.time.sleep=lambda seconds:None
        try:
            runner.atomic({'value':torch.tensor([2])},path)
        finally:
            runner.os.replace=replace
            runner.time.sleep=sleep
        assert len(calls)==4 and torch.load(path,weights_only=True)['value'].item()==2
        previous=hashlib.sha256(path.read_bytes()).hexdigest()
        calls=[]
        def permanent(src,dst):
            """Model a persistent denial without replacing the previous checkpoint."""
            calls.append(1)
            raise PermissionError('synthetic persistent denial')
        runner.os.replace=permanent
        runner.time.sleep=lambda seconds:None
        try:
            try:
                runner.atomic({'value':torch.tensor([3])},path)
                raise AssertionError('persistent failure was not raised')
            except PermissionError:
                pass
        finally:
            runner.os.replace=replace
            runner.time.sleep=sleep
        assert len(calls)==16 and hashlib.sha256(path.read_bytes()).hexdigest()==previous
        candidate=path.with_name(path.name+f'.{os.getpid()}.tmp')
        assert torch.load(candidate,weights_only=True)['value'].item()==3
        print('Transient retries and bounded permanent failure preserve checkpoint PASS',flush=True)
        if os.name=='nt':
            kernel=ctypes.WinDLL('kernel32',use_last_error=True)
            kernel.CreateFileW.argtypes=[ctypes.c_wchar_p,ctypes.c_uint32,ctypes.c_uint32,
                ctypes.c_void_p,ctypes.c_uint32,ctypes.c_uint32,ctypes.c_void_p]
            kernel.CreateFileW.restype=ctypes.c_void_p
            kernel.CloseHandle.argtypes=[ctypes.c_void_p]
            handle=kernel.CreateFileW(str(path),0x80000000,3,None,3,0x80,None)
            assert handle not in [None,ctypes.c_void_p(-1).value],ctypes.get_last_error()
            def release():
                """Hold a real file handle without delete sharing, then release it."""
                threading.Event().wait(.15)
                assert kernel.CloseHandle(handle)
            thread=threading.Thread(target=release)
            thread.start()
            runner.atomic({'value':torch.tensor([4])},path)
            thread.join()
            assert torch.load(path,weights_only=True)['value'].item()==4
            print('Real Windows destination-handle lock recovery PASS',flush=True)


if __name__=='__main__':
    main()
