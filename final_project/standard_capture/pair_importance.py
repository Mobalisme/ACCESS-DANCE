"""Which joint-pair relations does HPM-Rel actually use?  Pair-ablation readout (E-B5).
Train HPM-Rel (static gate) on all 8 UTD people, then for every pair set its gate to 0 and measure the
drop in the true-class probability, per class.  (Training-set readout: it describes the model, not
generalisation.)"""
import sys, json, numpy as np, torch
import hpm_relation_study as H
U = sys.argv[1]; out = sys.argv[2]
clips = H.load_utd(U)
y = np.array([c["y"] for c in clips])
W = [H.clip_windows(c, 1.0, [0.3, 0.4, 0.5, 0.6, 0.7]) for c in clips]
X = np.array([[H.represent(w, "nodes") for w in ws] for ws in W], np.float32)
pred, model, _ = H.fit("hpmrel_static", X.reshape(-1, *X.shape[2:]), np.repeat(y, 5), 0, 25)
Xc = torch.tensor(np.array([H.represent(H.clip_windows(c, 1.0, [0.5])[0], "nodes") for c in clips], np.float32))
names = ['nose','L_sh','R_sh','L_el','R_el','L_wr','R_wr','L_pinky','R_pinky','L_index','R_index','L_hip','R_hip','BODY']
pairs = [(names[i], names[j]) for i, j in zip(model.i.tolist(), model.j.tolist())]
with torch.no_grad():
    base = torch.softmax(model(Xc), -1).numpy()[np.arange(len(y)), y]
    a0 = model.a.data.clone()
    drop = np.zeros((len(pairs), len(H.CLASSES)))
    for p in range(len(pairs)):
        model.a.data = a0.clone(); model.a.data[p] = -1e4
        pr = torch.softmax(model(Xc), -1).numpy()[np.arange(len(y)), y]
        for c in range(len(H.CLASSES)):
            drop[p, c] = (base[y == c] - pr[y == c]).mean()
    model.a.data = a0
jdrop = np.zeros((len(names), len(H.CLASSES)))
with torch.no_grad():
    for jn, nm in enumerate(names):
        model.a.data = a0.clone()
        for p, (u, v) in enumerate(pairs):
            if nm in (u, v):
                model.a.data[p] = -1e4
        pr = torch.softmax(model(Xc), -1).numpy()[np.arange(len(y)), y]
        for c in range(len(H.CLASSES)):
            jdrop[jn, c] = (base[y == c] - pr[y == c]).mean()
    model.a.data = a0
print("joint-group ablation (drop in true-class prob):")
for ci, c in enumerate(H.CLASSES):
    print(f"  {c:12s}", [(names[k], round(float(jdrop[k, ci]), 2)) for k in np.argsort(-jdrop[:, ci])[:4]])
res = {c: [(f"{pairs[k][0]}-{pairs[k][1]}", round(float(drop[k, ci]), 3)) for k in np.argsort(-drop[:, ci])[:6]]
       for ci, c in enumerate(H.CLASSES)}
for c, v in res.items():
    print(f"{c:12s}", v)
json.dump(dict(joint_group_drop=jdrop.tolist(), joints=names, top_pairs=res, drop=drop.tolist(), pairs=pairs, classes=H.CLASSES), open(out, "w"), indent=1)
