import numpy as np
import torch, tempfile, os
from src.link_quality import LinkQualityModel

adj = np.array([[0,1,1,0],[1,0,1,1],[1,1,0,1],[0,1,1,0]], dtype=float)

def run(use_torch):
    lq = LinkQualityModel(adj, {}, seed=123, model_size_bytes=2*1024*1024,
                          client_levels=["Low","Medium","High","Low"])
    seq_orig = []
    snap = None
    for k in range(40):
        i, j = (k % 4), ((k+1) % 4)
        if adj[i, j] > 0:
            ok, _ = lq.transmit(i, j); seq_orig.append(ok)
        else:
            seq_orig.append(None)
        if k == 19:
            snap = lq.get_state()  # capture step-20 state
    if use_torch:
        tmp = tempfile.mkdtemp(); p = os.path.join(tmp, "lq.pt")
        torch.save(snap, p); snap = torch.load(p, weights_only=False)

    lq2 = LinkQualityModel(adj, {}, seed=123, model_size_bytes=2*1024*1024,
                           client_levels=["Low","Medium","High","Low"])
    for k in range(20):
        i, j = (k % 4), ((k+1) % 4)
        if adj[i, j] > 0:
            ok, _ = lq2.transmit(i, j); assert ok == seq_orig[k]
    lq2.load_state(snap)
    seq_restored = []
    for k in range(20, 40):
        i, j = (k % 4), ((k+1) % 4)
        if adj[i, j] > 0:
            ok, d = lq2.transmit(i, j); seq_restored.append(ok)
        else:
            seq_restored.append(None)
    match = (seq_orig[20:40] == seq_restored)
    print(("torch " if use_torch else "direct"), "resume matches:", match)
    return match

ok1 = run(False)
ok2 = run(True)
assert ok1 and ok2, "LINK QUALITY RESUME MISMATCH"
print("LINK QUALITY SAVE/RESTORE OK")
