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
        while c := f.read(100_000_000):
            i += 1
            with open(out + "/" + str(i), "w+b") as g:
                g.write(c)

def add(x, cd):
    for i in x:
        os.system(f"bash -c 'cd {cd} && git add {i} && git commit -m 'Commit shards' && git push origin main' >> log")

def commit(file, key = api_key):
    if not os.path.exists("./Orion"):
        os.system("git clone https://github.com/nav-smith-is-a-nickname/Orion.git >> log")
    os.system(f"rm -rf Orion/{file}_shards >> log")
    os.system(f"bash -c 'cd Orion && mkdir {file}_shards && git add {file}_shards && git remote set-url origin https://{key}@https://github.com/nav-smith-is-a-nickname/Orion.git' >> log")
    chunk(file, f"./Orion/{file}_shards")
    l = os.listdir(f"./Orion/{file}_shards")
    for i in l:
        add(f"{file}_shards/{i}", "./Orion")
    os.system("rm -rf Orion")