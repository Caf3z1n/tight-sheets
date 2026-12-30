import sys,json,os
sys.argv=["x","0","0","te","0","1"]
import b139s as b
from concurrent.futures import ProcessPoolExecutor as P
os.makedirs("te",exist_ok=True)
if __name__=="__main__":
    with P(3) as e: list(e.map(b.one,json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","training","blocos.json")))["te"]))
