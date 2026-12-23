import requests
s=requests.Session()
s.mount('https://',requests.adapters.HTTPAdapter(max_retries=4))
def get(url):
 r=s.get(url,timeout=30);r.raise_for_status();return r
from pathlib import Path
import csv,hashlib,concurrent.futures
D=Path('.p0')
R=Path('benchmarks/p0')
base='https://raw.githubusercontent.com/karolpiczak/ESC-50/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/'
ced='https://huggingface.co/mispeech/ced-tiny/resolve/ace276d29dd0bb3f3517b0fa8cf300738c409019/'
yam='https://huggingface.co/zeropointnine/yamnet-onnx/resolve/ac2ca3bd45d12ec1f19f1144205ea529b4e9dedf/'
def fetch(item):
 name,url=item
 p=D/name
 if not p.exists():
  p.write_bytes(get(url).content)
 return name,hashlib.sha256(p.read_bytes()).hexdigest()
assets={'esc.csv':base+'meta/esc50.csv','ced.onnx':ced+'model.onnx','config.json':ced+'config.json','yam.onnx':yam+'yamnet.onnx','yam.csv':yam+'yamnet_class_map.csv'}
fetch(('esc.csv',assets['esc.csv']))
classes='dog rooster pig cow frog cat hen insects sheep crow rain sea_waves crackling_fire crickets chirping_birds water_drops wind pouring_water toilet_flush thunderstorm crying_baby sneezing clapping breathing coughing footsteps laughing brushing_teeth snoring drinking_sipping door_wood_knock mouse_click keyboard_typing door_wood_creaks can_opening washing_machine vacuum_cleaner clock_alarm clock_tick glass_breaking helicopter chainsaw siren car_horn engine train church_bells airplane fireworks hand_saw'.split()
rows=[r for r in csv.DictReader((D/'esc.csv').open()) if r['fold']=='1' and r['category'] in classes]
assert len(rows)==400
assets.update({r['filename']:base+'audio/'+r['filename'] for r in rows})
with concurrent.futures.ThreadPoolExecutor(6) as pool:
 hashes=list(pool.map(fetch,assets.items()))
with (R/'manifest.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['file','sha256']);w.writerows(hashes)
print(len(hashes))
