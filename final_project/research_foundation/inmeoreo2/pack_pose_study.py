from pathlib import Path
import hashlib
import json
import zipfile

root=Path('HPM-Pose-Study')
output=Path('ACCESS_DANCE_HPM_Pose_Study.zip')
bundle=[]
for path in root.rglob('*'):
    if not path.is_file(): continue
    name=path.relative_to(root)
    if '__pycache__' in name.parts or path.suffix=='.pyc': continue
    if name.parts[0]=='data' and not (len(name.parts)>1 and (name.parts[1]=='rgb' or name.name in ('manifest.json','frames.json','boxes.npz'))): continue
    if name.parts[0]=='action' and path.suffix not in ('.csv',) and path.name!='poses_2d.npz': continue
    if name.parts[0]=='UnityPilot' and name.parts[1] not in ('Assets','Packages','ProjectSettings'): continue
    bundle.append((path,name.as_posix()))
with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for path,name in sorted(bundle): z.write(path,'HPM-Pose-Study/'+name)
with zipfile.ZipFile(output) as z:
    assert z.testzip() is None
    for name in ('README.md','infer.py','pose.py','data/manifest.json','action/fusion_metrics.csv','ACCESS_DANCE_HPM_Pose_Report.html','runs/hex/epoch_014.pt'):
        assert 'HPM-Pose-Study/'+name in z.namelist()
print(output.name,output.stat().st_size,hashlib.sha256(output.read_bytes()).hexdigest(),len(bundle))
