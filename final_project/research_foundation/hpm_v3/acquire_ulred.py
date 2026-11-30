"""Fetch only the openly licensed seated-twist entries from two UL-RED archives."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen
import zipfile


SOURCES = {
    "S01":"https://datacat.liverpool.ac.uk/2729/1/S01.zip",
    "S02":"https://datacat.liverpool.ac.uk/2729/2/S02.zip",
}
DATA_URL = "https://datacat.liverpool.ac.uk/2729/"


class RemoteArchive(io.RawIOBase):
    def __init__(self,url):
        self.url,self.pos,self.received = url,0,0
        with urlopen(Request(url,method="HEAD"),timeout=18) as req:
            self.size = int(req.headers["Content-Length"])

    def seekable(self):
        return True

    def seek(self,offset,whence=io.SEEK_SET):
        offset += {io.SEEK_SET:0,io.SEEK_CUR:self.pos,io.SEEK_END:self.size}[whence]
        if offset<0:
            raise OSError("Cannot seek before archive beginning")
        self.pos=offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self,amount=-1):
        end = self.size if amount<0 else min(self.size,self.pos+amount)
        if self.pos>=end:
            return b""
        if self.received+end-self.pos>40_000_000:
            raise ValueError("Reached byte budget for the archive subset")
        req=Request(self.url,headers={"Range":f"bytes={self.pos}-{end-1}"})
        with urlopen(req,timeout=25) as resp:
            expect=f"bytes {self.pos}-{end-1}/{self.size}"
            if resp.status!=206 or resp.headers.get("Content-Range")!=expect:
                raise OSError("Required HTTP Range response was not returned")
            data=resp.read(end-self.pos)
        if len(data)!=end-self.pos:
            raise OSError("Incomplete range")
        self.pos=end
        self.received+=len(data)
        return data


def run(output):
    output.mkdir(parents=True,exist_ok=True)
    artifacts=[]
    for person,url in SOURCES.items():
        with zipfile.ZipFile(RemoteArchive(url)) as archive:
            clip_candidates=[]
            for entry in archive.infolist():
                n=entry.filename.casefold()
                if f"seatedupperbodytwistr1{person.casefold()}" in n and not entry.is_dir():
                    clip_candidates.append(entry)
            clips=[item for item in clip_candidates if item.filename.lower().endswith((".mp4",".avi"))]
            clean=[item for item in clip_candidates if "/clean/" in item.filename.lower()
                   and item.filename.lower().endswith((".amc",".csv"))]
            subset=[*sorted(clips,key=lambda x:x.file_size)[:1],*sorted(clean,key=lambda x:x.file_size)[:2]]
            print(person,[item.filename for item in subset],flush=True)
            for index,item in enumerate(subset):
                if item.file_size>14_000_000:
                    continue
                data=archive.read(item)
                name=f"ULRED_{person}_twist_{index}"+Path(item.filename).suffix
                (output/name).write_bytes(data)
                artifacts.append(dict(local_file=name, person_id=f"ULRED_{person}", recording_id=f"ULRED_{person}_twist_R1",
                                      target_study_id="07", review_status="supplementary_external_unreviewed",
                                      dataset=DATA_URL, archive_url=url, archive_member=item.filename,
                                      license="CC BY 4.0", sha256=hashlib.sha256(data).hexdigest()))
    (output/"external_acquisition.json").write_text(json.dumps(artifacts,indent=2),encoding="utf-8")
    print(f"Acquired {len(artifacts)} public subset files.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    run(p.parse_args().output)
