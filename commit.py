import requests, os
from google.colab import userdata

try:
    api_key = userdata.get('GITHUB_TOKEN')
except:
    pass

def chunk(file, out = None):
    out = out if out is not None else f"{file}_shards"
    with open(file, "rb") as f:
        i = 0
        try:
            os.mkdir(out)
        except:
            os.system(f"rm -rf {out} && mkdir {out}")
        while c := f.read(10_000_000):
            i += 1
            with open(out + "/" + str(i), "w+b") as g:
                g.write(c)

def commit(file, key = api_key):
    if not os.path.exists("./Orion"):
        os.system("git clone https://github.com/nav-smith-is-a-nickname/Orion.git")
    chunk(file, f"./Orion/{file}_shards")
    os.system(f"cd Orion && git add {file}_shards && git commit -m 'Commit shards' && git remote set-url origin https://{key}@https://github.com/nav-smith-is-a-nickname/Orion.git && git push origin main")
    os.system("rm -rf Orion")