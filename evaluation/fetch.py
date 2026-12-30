import re,sys,urllib.request as U,urllib.parse as P,concurrent.futures as F,pathlib
B="https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
def ls(prefix,delim="/"):
    out=[];tok=None
    while 1:
        u=B+"?list-type=2&max-keys=1000&prefix="+P.quote(prefix)+(f"&delimiter={delim}" if delim else "")+(("&continuation-token="+P.quote(tok,safe="")) if tok else "")
        x=U.urlopen(u,timeout=60).read().decode()
        out+=re.findall(r"<CommonPrefixes><Prefix>([^<]+)|<Key>([^<]+)",x)
        m=re.search(r"<NextContinuationToken>([^<]+)",x)
        if not m: break
        tok=m[1]
    return [a or b for a,b in out]
def get(k,p):
    p=pathlib.Path(p)
    if p.exists(): return
    p.parent.mkdir(parents=True,exist_ok=True)
    for i in range(4):
        try: d=U.urlopen(B+P.quote(k),timeout=60).read(); p.write_bytes(d); return
        except Exception as e:
            err=e
    print("fail",k,err)
if __name__=="__main__":
    jobs=[]
    for scroll,scan,pat in [("PHerc0139","20250728140407-9.362um",r"-w0\d\d_"),("PHercParis4","20260411134726-2.4um",r"202607011831\d\d-w"),("PHerc0500P2","20250820143440-9.362um",r"wrap\d\d_"),("PHerc1667","20251217075048-2.399um",r"-w0\d\d_")]:
        for s in ls(scroll+"/segments/"):
            if re.search(pat,s):
                n=s.split("/")[2]; ts=n.split("-")[0]
                for f in ("meta.json","x.tif","y.tif","z.tif"):
                    jobs.append((f"{s}mesh/{ts}-on-{scan}.tifxyz/{f}",f"mesh/{scroll}/{n}/{f}"))
    print(len(jobs))
    with F.ThreadPoolExecutor(24) as ex: list(ex.map(lambda j:get(*j),jobs))
