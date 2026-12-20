"""Download the CC0 hurdy-gurdy photos from the official museum APIs (no scraping).

Cleveland Museum of Art Open Access API  https://openaccess-api.clevelandart.org/api/artworks/<id>
The Met Collection API                    https://collectionapi.metmuseum.org/public/collection/v1/objects/<id>

Only records whose licence field is CC0 / public domain are downloaded. Originals go to data/raw/ (never
modified) and every image gets a row in data/raw/sources.csv with the licence field exactly as returned.
"""
import csv, datetime as dt, hashlib, io, json, time, urllib.request
from pathlib import Path
from PIL import Image

UA = {"User-Agent": "flux-lora-research/0.1 (personal non-commercial project)"}
CMA = "https://openaccess-api.clevelandart.org/api/artworks/"
MET = "https://collectionapi.metmuseum.org/public/collection/v1/objects/"
CMA_IDS = [399214, 98685, 98655]            # 2020.422, 1918.378, 1918.354 (found by API search)
MET_IDS = [504237, 501646, 501645, 501642]  # the 4 Met hurdy-gurdies (found by API search)
OUT = Path("data/raw"); OUT.mkdir(parents=True, exist_ok=True)
TODAY = dt.date.today().isoformat()


def get(url, raw=False):
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                b = r.read()
            return b if raw else json.loads(b)
        except Exception as e:
            print("  retry", i + 1, url, e); time.sleep(4 * (i + 1))
    raise RuntimeError(f"failed: {url}")


rows = []


def save(museum, obj_id, accession, title, date, culture, licence_field, licence_value, obj_url, n, url):
    b = get(url, raw=True); time.sleep(1)
    im = Image.open(io.BytesIO(b))
    fn = OUT / f"{museum.lower()}_{accession.replace('.', '-')}_{n:02d}{Path(url).suffix.lower()}"
    fn.write_bytes(b)
    rows.append(dict(file=str(fn), museum=museum, object_id=obj_id, accession_number=accession, title=title,
                     date=date, culture=culture, image_url=url, object_url=obj_url,
                     licence_field=licence_field, licence_value=licence_value,
                     width=im.width, height=im.height, sha256=hashlib.sha256(b).hexdigest(), download_date=TODAY))
    print(f"  {fn.name}: {im.width}x{im.height}", flush=True)


for oid in CMA_IDS:
    o = get(CMA + str(oid))["data"]; time.sleep(1)
    lic = o.get("share_license_status")
    print(o["accession_number"], o["title"], "| share_license_status =", repr(lic))
    if lic != "CC0":
        print("  skipped: not CC0"); continue
    imgs = [o["images"]] + (o.get("alternate_images") or [])
    for n, im in enumerate(imgs):
        save("CMA", oid, o["accession_number"], o["title"], o.get("creation_date"), "; ".join(o.get("culture") or []),
             "share_license_status", lic, o.get("url"), n, im["print"]["url"])

for oid in MET_IDS:
    o = get(MET + str(oid)); time.sleep(1)
    lic = o.get("isPublicDomain")
    print(o["accessionNumber"], o["title"], "| isPublicDomain =", repr(lic))
    if lic is not True:
        print("  skipped: not public domain"); continue
    urls = [o["primaryImage"]] + (o.get("additionalImages") or [])
    for n, u in enumerate(urls):
        save("Met", oid, o["accessionNumber"], o["title"], o.get("objectDate"), o.get("culture") or o.get("country"),
             "isPublicDomain", lic, o.get("objectURL"), n, u)

with open(OUT / "sources.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "images ->", OUT / "sources.csv")
