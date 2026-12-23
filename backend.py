# BACKEND: rumus, langkah, dan AI
import json, math, requests
from scipy import stats

C = math.comb
def f(v): return f"{v:.5g}"

# nama: parameter (nama, default, min, maks), x default, objek scipy, rumus, substitusi angka
D = {
 "Binomial": dict(diskrit=True, p=[("n",10,1,200),("p",0.5,0.01,0.99)], x=5,
    obj=lambda n,p: stats.binom(n,p), rumus=r"P(X=k)=\binom{n}{k}p^k(1-p)^{n-k}",
    ganti=lambda k,n,p: [rf"\binom{{{n}}}{{{k}}}={C(n,k) if 0<=k<=n else 0}", rf"p^k={p}^{{{k}}}", rf"(1-p)^{{n-k}}={f(1-p)}^{{{n-k}}}"]),
 "Hipergeometrik": dict(diskrit=True, p=[("N",50,1,1000),("K",5,0,1000),("n",10,1,200)], x=1,
    obj=lambda N,K,n: stats.hypergeom(N,K,n), rumus=r"P(X=k)=\frac{\binom{K}{k}\binom{N-K}{n-k}}{\binom{N}{n}}",
    ganti=lambda k,N,K,n: [rf"\binom{{{K}}}{{{k}}}={C(K,k) if k>=0 else 0}", rf"\binom{{{N-K}}}{{{n-k}}}={C(N-K,n-k) if n>=k else 0}", rf"\binom{{{N}}}{{{n}}}={f(C(N,n))}"]),
 "Geometrik": dict(diskrit=True, p=[("p",0.3,0.02,0.99)], x=3,
    obj=lambda p: stats.geom(p), rumus=r"P(X=k)=(1-p)^{k-1}p",
    ganti=lambda k,p: [rf"(1-p)^{{k-1}}={f(1-p)}^{{{k-1}}}", rf"p={p}"]),
 "Poisson": dict(diskrit=True, p=[("lambda",4.0,0.1,100.0)], x=2,
    obj=lambda **q: stats.poisson(q["lambda"]), rumus=r"P(X=k)=\frac{\lambda^k e^{-\lambda}}{k!}",
    ganti=lambda k,**q: [rf"\lambda^k={q['lambda']}^{{{k}}}", rf"e^{{-\lambda}}={f(math.exp(-q['lambda']))}", rf"k!={k}!"]),
 "Normal": dict(diskrit=False, p=[("mu",70.0,-1e6,1e6),("sigma",10.0,0.01,1e6)], x=80.0,
    obj=lambda mu,sigma: stats.norm(mu,sigma), rumus=r"f(x)=\frac{1}{\sigma\sqrt{2\pi}}e^{-\frac12\left(\frac{x-\mu}{\sigma}\right)^2}",
    ganti=lambda x,mu,sigma: [rf"z=\frac{{{x}-{mu}}}{{{sigma}}}={f((x-mu)/sigma)}"]),
 "Uniform": dict(diskrit=False, p=[("a",0.0,-1e6,1e6),("b",10.0,-1e6,1e6)], x=4.0,
    obj=lambda a,b: stats.uniform(a,b-a), rumus=r"f(x)=\frac{1}{b-a},\ a\le x\le b",
    ganti=lambda x,a,b: [rf"b-a={f(b-a)}"]),
 "Gamma": dict(diskrit=False, p=[("alpha",2.0,1.0,100.0),("beta",2.0,0.01,1000.0)], x=3.0,
    obj=lambda alpha,beta: stats.gamma(alpha,scale=beta), rumus=r"f(x)=\frac{x^{\alpha-1}e^{-x/\beta}}{\Gamma(\alpha)\beta^\alpha}",
    ganti=lambda x,alpha,beta: [rf"\Gamma(\alpha)={f(math.gamma(alpha))}", rf"\beta^\alpha={f(beta**alpha)}", rf"e^{{-x/\beta}}={f(math.exp(-x/beta))}"]),
 "Beta": dict(diskrit=False, p=[("alpha",2.0,1.0,100.0),("beta",3.0,1.0,100.0)], x=0.4,
    obj=lambda alpha,beta: stats.beta(alpha,beta), rumus=r"f(x)=\frac{x^{\alpha-1}(1-x)^{\beta-1}}{B(\alpha,\beta)}",
    ganti=lambda x,alpha,beta: [rf"B(\alpha,\beta)={f(math.gamma(alpha)*math.gamma(beta)/math.gamma(alpha+beta))}"]),
}

def hitung(nama, q, x):
    if nama == "Uniform" and q["b"] <= q["a"]: raise ValueError("b harus lebih besar dari a")
    if nama == "Hipergeometrik" and max(q["K"], q["n"]) > q["N"]: raise ValueError("K dan n tidak boleh lebih dari N")
    d = D[nama]; X = d["obj"](**q); cdf = float(X.cdf(x))
    if d["diskrit"]:
        s, nilai = "k", float(X.pmf(x))
        hasil = {f"P(X = {x})": nilai, f"P(X ≤ {x})": cdf, f"P(X ≥ {x})": float(X.sf(x-1))}
    else:
        s, nilai = "x", float(X.pdf(x))
        hasil = {f"Kepadatan f({x})": nilai, f"P(X ≤ {x})": cdf, f"P(X > {x})": float(X.sf(x))}
    mean, var = float(X.mean()), float(X.var())
    tahu = ",\\ ".join(rf"\text{{{k}}}={v}" for k, v in q.items())
    langkah = [("Tulis yang diketahui", rf"{tahu},\ {s}={x}"), ("Pakai rumus", d["rumus"])]
    langkah += [("Hitung bagiannya", t) for t in d["ganti"](x, **q)]
    langkah += [("Gabungkan", rf"\text{{hasil}}={f(nilai)}"),
                ("Jumlahkan (diskrit) atau integralkan (kontinu)", rf"P(X\le {x})={f(cdf)}"),
                ("Rata-rata dan variansi", rf"E[X]={f(mean)},\ Var(X)={f(var)}")]
    return dict(X=X, hasil=hasil, mean=mean, var=var, langkah=langkah)

def ai(data, key, model="gemini-3.5-flash-lite"):
    prompt = f"""Kamu dosen statistika. Data: {json.dumps(data, ensure_ascii=False)}
Balas JSON: {{"ringkasan":"rangkuman semua hasil, bahasa Indonesia sederhana","soal":[{{"pertanyaan":"studi kasus","jawaban":"penjelasan"}}]}}
Buat 3 soal STUDI KASUS. Setiap soal wajib berupa cerita nyata 3-4 kalimat (misalnya pabrik, kampus, rumah sakit, atau toko) dengan tokoh atau tempat, yang cocok dengan jenis distribusi dan parameternya.
Akhiri dengan pertanyaan memakai bahasa sehari-hari, misalnya "berapa peluang tepat 5 produk cacat?", bukan "berapa nilai P(X=5)".
Jawaban berisi: alasan memakai distribusi ini, nilai yang diketahui, hasil, dan kesimpulan sesuai cerita.
Pakai hanya angka dari data, jangan menghitung ulang. Bulatkan 4 angka di belakang koma. Tanpa LaTeX."""
    r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": key}, timeout=60,
        json={"contents":[{"parts":[{"text":prompt}]}], "generationConfig":{"responseMimeType":"application/json"}})
    r.raise_for_status()
    return json.loads(r.json()["candidates"][0]["content"]["parts"][0]["text"])
