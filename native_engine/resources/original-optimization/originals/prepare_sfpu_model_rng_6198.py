"""Keep the literal reader's declared but unused output-address argument."""
import inspect
from pathlib import Path
import prepare_sfpu_model_rng_6197 as parent

code=inspect.getsource(parent.recognize)
old='[(0,[0]),(2,[2,1])]';new='[(0,[0,1]),(2,[2,1])]'
assert code.count(old)==1
code=code.replace(old,new)
namespace=dict(vars(parent))
exec(compile(code,str(Path(__file__).resolve()),'exec'),namespace)
parent.recognize=namespace['recognize']
parent.__file__=__file__
if __name__=='__main__':parent.main()
