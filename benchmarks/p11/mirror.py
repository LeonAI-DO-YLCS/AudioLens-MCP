from pathlib import Path
import requests,hashlib
s=requests.Session()
s.mount('https://',requests.adapters.HTTPAdapter(max_retries=4))
name='Cnn14_DecisionLevelMax_mAP=0.385.pth'
item={'checksum':'md5:70539c43c18b6a289b3199c503a82c5a','links':{'self':'https://huggingface.co/FerventOrange/cutpoint-models/resolve/main/panns/Cnn14_DecisionLevelMax_mAP%3D0.385.pth?download=1'}}
p=Path('.p11/weights/hf.pth')
with s.get(item['links']['self'],stream=True,timeout=90) as r:
 r.raise_for_status()
 with p.open('wb') as f:
  for b in r.iter_content(1048576):f.write(b)
assert 'md5:'+hashlib.file_digest(p.open('rb'),'md5').hexdigest()==item['checksum']
print(hashlib.file_digest(p.open('rb'),'sha256').hexdigest())
