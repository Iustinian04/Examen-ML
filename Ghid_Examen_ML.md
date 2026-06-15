# Ghid de pregătire — Examen Învățare Automată (ML)

> Material de studiu sintetizat din cursurile din `curs_sergiu/` și laboratoarele din `Labs/`, structurat pe baza modelelor de examen (`Model ML.pdf`, `Model ML Ciprian.pdf`) și a rezolvărilor (`Examen_ML.pdf`, `Examen_ML_Ciprian.pdf`).
>
> **Complement:** pentru toate noțiunile din laboratoare (K-Means, DBSCAN, K-NN, SVM, PyTorch, YOLO etc.) vezi [`Ghid_Labs_ML.md`](Ghid_Labs_ML.md).
>
> Examenul are de obicei 4 părți:
> - **A.** Întrebări grilă (concepte) — ~4p
> - **B./C./D.** Întrebări deschise: explicații, derivări matematice, exemple numerice fictive — ~6p
>
> Sfat: la subiectele deschise sunt apreciate (1) **ipotezele** modelului, (2) **derivarea/demonstrația**, (3) un **exemplu numeric** propriu.

---

## Cuprins

1. [Fundamente de probabilități și teorema lui Bayes](#1-fundamente-de-probabilități-și-teorema-lui-bayes)
2. [MLE — Maximum Likelihood Estimation](#2-mle--maximum-likelihood-estimation)
3. [MAP — Maximum A Posteriori & conjugate priors](#3-map--maximum-a-posteriori--conjugate-priors)
4. [Distribuții de probabilitate utile](#4-distribuții-de-probabilitate-utile)
5. [Regresia liniară (OLS)](#5-regresia-liniară-ols)
6. [Naive Bayes — clasificator generativ și liniar](#6-naive-bayes--clasificator-generativ-și-liniar)
7. [Regresia logistică](#7-regresia-logistică)
8. [Generativ vs. discriminativ (NB vs. LogReg)](#8-generativ-vs-discriminativ-nb-vs-logreg)
9. [Optimizare](#9-optimizare)
10. [Metrici și evaluare](#10-metrici-și-evaluare)
11. [Curse of Dimensionality & Manifold Hypothesis](#11-curse-of-dimensionality--manifold-hypothesis)
12. [Formule esențiale (cheat sheet)](#12-formule-esențiale-cheat-sheet)
13. [Întrebări grilă de antrenament + răspunsuri](#13-întrebări-grilă-de-antrenament--răspunsuri)
14. [Subiecte deschise rezolvate (în stilul examenului)](#14-subiecte-deschise-rezolvate-în-stilul-examenului)
15. [PyTorch — pipeline de antrenare](#15-pytorch--pipeline-de-antrenare)
16. [CNN 1D — arhitecturi și calcule (examen Ciprian)](#16-cnn-1d--arhitecturi-și-calcule-examen-ciprian)

---

## 1. Fundamente de probabilități și teorema lui Bayes

**Probabilitatea condiționată** (pentru evenimente *dependente* $A$ și $B$):
$$
P(A,B) = P(A)\,P(B\mid A) = P(B)\,P(A\mid B)
$$

**Probabilitatea marginală** (suma ponderată peste toate partițiile):
$$
P(B) = \sum_{A_i} P(B, A_i) = \sum_{A_i} P(A_i)\,P(B\mid A_i)
$$

**Teorema lui Bayes** (rezultă direct din regula 1):
$$
P(A\mid B) = \frac{P(A)\,P(B\mid A)}{P(B)}
\qquad\Longleftrightarrow\qquad
\text{posterior} = \frac{\text{prior} \times \text{likelihood}}{\text{marginal}}
$$

**Interpretare:** „ne actualizăm convingerile (beliefs) după ce considerăm dovezile (evidence)".

- $P(A)$ — **prior** (ce credeam înainte de date)
- $P(B\mid A)$ — **likelihood** (cât de bine explică parametrul datele)
- $P(A\mid B)$ — **posterior** (convingerea actualizată)
- $P(B)$ — **marginal / evidence** (constantă de normalizare, notată uneori $Z$; nu influențează $\arg\max$)

---

## 2. MLE — Maximum Likelihood Estimation

### Idee
Găsim parametrul $\theta$ care **maximizează probabilitatea datelor observate** $D=\{x_1,\dots,x_N\}$. Este o abordare **frecventistă** (parametrii sunt constante necunoscute, nu variabile aleatoare).

Pentru date i.i.d. (independente și identic distribuite), likelihood-ul este un **produs**:
$$
\hat{\theta}_{\text{MLE}} = \operatorname*{argmax}_{\theta} P_\theta(D) = \operatorname*{argmax}_{\theta} \prod_{i=1}^{N} p_\theta(x_i)
$$

### Rețeta de calcul
1. Trecem la **log-likelihood** $\ell(\theta) = \log \mathcal{L}(\theta)$ (logaritmul e monoton crescător ⇒ același argmax; transformă produsul în sumă).
2. Derivăm și **egalăm cu zero**: $\dfrac{\partial \ell}{\partial \theta} = 0$ (punct de extrem).
3. Verificăm **derivata a doua** $< 0$ (maxim, nu minim).

### Exemplu canonic: moneda (Bernoulli)
Date $D=\{1,1,1,1,0\}$, fiecare $x_i \sim \text{Bernoulli}(\theta)$, cu $p_\theta(x)=\theta^x(1-\theta)^{1-x}$.

Log-likelihood, cu $c=\sum_i x_i$ (număr de „1") și $N-c$ (număr de „0"):
$$
\ell(\theta) = c\log\theta + (N-c)\log(1-\theta)
$$
Derivând și egalând cu 0:
$$
\frac{c}{\theta} - \frac{N-c}{1-\theta} = 0 \;\Rightarrow\; \boxed{\hat{\theta}_{\text{MLE}} = \frac{c}{N} = \frac{\sum_i x_i}{N}}
$$

**Concluzie:** MLE-ul este pur și simplu **frecvența relativă** a evenimentului (nr. apariții / total).

### Problema MLE
Pentru $D=\{1,1,1,1,0\}$, $\hat{\theta}_{\text{MLE}}=4/5$ — estimare proastă pentru o monedă reală. Dacă datele sunt puține sau dominate de o valoare (ex. niciun „0"), MLE dă predicții slabe (probabilitate 0 pentru evenimente nevăzute).

**Soluție rapidă:** *smoothing* (adăugăm $m$ „halucinații" de fiecare tip):
$$
\hat{\theta} = \frac{c+m}{N+2m}
$$
Dar cât de mare să fie $m$? → ne duce spre **MAP**.

---

## 3. MAP — Maximum A Posteriori & conjugate priors

### Idee
Abordare **bayesiană**: tratăm $\theta$ ca variabilă aleatoare cu o distribuție **prior** $P(\theta)$. Astfel introducem **cunoștințe a priori** despre lume.
$$
\hat{\theta}_{\text{MAP}} = \operatorname*{argmax}_{\theta} P(\theta\mid D)
= \operatorname*{argmax}_{\theta} P(D\mid\theta)P(\theta)
= \operatorname*{argmax}_{\theta} \Big[\underbrace{\log P(D\mid\theta)}_{\text{log-likelihood (MLE)}} + \underbrace{\log P(\theta)}_{\text{prior}}\Big]
$$

> **MAP = MLE + prior.** Marginala $P(D)$ se ignoră fiindcă nu depinde de $\theta$ (nu schimbă $\arg\max$).

### Conjugate prior (a priori conjugată)
Alegem pentru prior o distribuție care are **aceeași formă funcțională** ca likelihood-ul. Atunci **posteriorul are aceeași formă ca priorul**, ceea ce simplifică enorm calculele (derivata are aceeași formă ca la MLE).

> **La ce folosim conjugata a priori?** → la **estimarea MAP** (răspuns clasic de grilă).

**Exemplu: Beta este conjugata Binomialei/Bernoulli.**

Likelihood Binomial: $\propto \theta^c(1-\theta)^{d}$, unde $d = N-c$.

Prior Beta:
$$
\text{Beta}(\theta\mid\alpha,\beta) = \frac{1}{B(\alpha,\beta)}\,\theta^{\alpha-1}(1-\theta)^{\beta-1},
\qquad B(\alpha,\beta)=\frac{\Gamma(\alpha+\beta)}{\Gamma(\alpha)\Gamma(\beta)}
$$

Posterior (produsul lor) → tot o Beta:
$$
P(\theta\mid D) \propto \theta^{c+\alpha-1}(1-\theta)^{d+\beta-1} = \text{Beta}(c+\alpha,\; d+\beta)
$$

Estimatorul MAP (modul distribuției Beta este $\frac{\alpha-1}{\alpha+\beta-2}$):
$$
\boxed{\hat{\theta}_{\text{MAP}} = \frac{c+\alpha-1}{N+\alpha+\beta-2}}
$$

**Interpretare:** $\alpha-1$ și $\beta-1$ acționează ca un număr „efectiv" de observații hallucinated de „1" și „0". Observând $m$ de „1" și $m$ de „0", creștem $\alpha$ și $\beta$ cu $m$. Posteriorul de azi devine priorul de mâine (actualizare incrementală).

- $\lambda$/prior mic ⇒ MAP ≈ MLE (risc de overfitting).
- prior prea puternic ⇒ datele nu mai pot schimba convingerile (underfitting).

### Exemplu numeric (alegeri)
$N=500$ alegători, $y=287$ voturi pentru candidatul A, prior $\text{Beta}(\alpha=3,\beta=2)$:
$$
\hat{\theta}_{\text{MAP}} = \frac{287+3-1}{500+3+2-2} \approx 0.5765, \qquad
\hat{\theta}_{\text{MLE}} = \frac{287}{500} = 0.5740
$$

---

## 4. Distribuții de probabilitate utile

| Distribuție | Modelează | PMF/PDF | Conjugata |
|---|---|---|---|
| **Bernoulli** | 1 încercare binară (0/1) | $\theta^k(1-\theta)^{1-k}$ | Beta |
| **Binomială** | $c$ succese din $N$ încercări binare | $\binom{N}{c}\theta^c(1-\theta)^{N-c}$ | Beta |
| **Categorială** | **1 eveniment** cu $K$ categorii | $\prod_i \theta_i^{[x=i]}$ | Dirichlet |
| **Multinomială** | **$N$ evenimente** cu $K$ categorii (counts) | $\frac{N!}{c_1!\cdots c_k!}\prod_i\theta_i^{c_i}$ | Dirichlet |
| **Normală (Gaussiană)** | valori continue | $\frac{1}{\sigma\sqrt{2\pi}}e^{-\frac{(x-\mu)^2}{2\sigma^2}}$ | Normal-Inverse-Gamma |

> **Atenție grilă!** Distribuția **categorială** modelează probabilitatea unei apariții după **1 singur eveniment** (generalizează Bernoulli la $K$ clase). Pentru **$N$ evenimente** se folosește **multinomiala**.

**Constrângere:** la categorială/multinomială $\sum_{i=1}^k \theta_i = 1$.

**MLE multinomial** (derivat cu multiplicatori Lagrange pentru constrângerea $\sum\theta_i=1$):
$$
\hat{\theta}_{i,\text{MLE}} = \frac{c_i}{N} = \frac{c_i}{\sum_j c_j}
$$

**MAP multinomial** cu prior **Dirichlet**$(\alpha)$:
$$
\hat{\theta}_{i,\text{MAP}} = \frac{\alpha_i + c_i - 1}{\sum_{j=1}^k \alpha_j + N - k}
$$

**Funcția Gamma** $\Gamma(z)=\int_0^\infty t^{z-1}e^{-t}\,dt$ extinde factorialul: $\Gamma(n)=(n-1)!$ și $\Gamma(z+1)=z\Gamma(z)$.

**Media și varianța Beta:** $\bar\theta=\frac{\alpha}{\alpha+\beta}$, $\sigma_\theta^2=\frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}$.

---

## 5. Regresia liniară (OLS)

### Model
$$
y_i = \mathbf{x}_i^\top \mathbf{w} + \epsilon_i, \qquad \epsilon_i \sim \mathcal{N}(0,\sigma^2)
$$
Fiecare vector $\mathbf{x}_i$ are un „1" adăugat pentru bias $b$. Matricea de design $\mathbf{X}$ are pe fiecare linie un exemplu.

### Funcția de cost — Sum of Squared Errors / MSE
$$
\text{SSR} = \sum_i (y_i - \mathbf{x}_i^\top\mathbf{w})^2 = (\mathbf{y}-\mathbf{X}\mathbf{w})^\top(\mathbf{y}-\mathbf{X}\mathbf{w}),
\qquad
\text{MSE} = \frac{1}{N}\sum_i (y_i - \mathbf{x}_i^\top\mathbf{w})^2
$$

### Soluția analitică (Ordinary Least Squares)
Punem gradientul = 0:
$$
\nabla_{\mathbf{w}}\,\text{SSR} = -2\mathbf{X}^\top(\mathbf{y}-\mathbf{X}\mathbf{w}) = 0
\;\Rightarrow\; (\mathbf{X}^\top\mathbf{X})\mathbf{w} = \mathbf{X}^\top\mathbf{y}
$$
Dacă $\mathbf{X}^\top\mathbf{X}$ este inversabilă:
$$
\boxed{\hat{\mathbf{w}} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}}
$$

> **Legătura MSE ↔ MLE:** dacă presupunem zgomot **gaussian** $\epsilon\sim\mathcal{N}(0,\sigma^2)$, atunci maximizarea log-likelihood-ului ⇔ minimizarea MSE. De aceea MSE este funcția de cost „naturală" pentru regresia liniară.

**Pași derivare gradient (de reținut):**
$$
\nabla_{\mathbf{w}}(\mathbf{y}^\top\mathbf{y} - 2\mathbf{y}^\top\mathbf{X}\mathbf{w} + \mathbf{w}^\top\mathbf{X}^\top\mathbf{X}\mathbf{w})
= -2\mathbf{X}^\top\mathbf{y} + 2\mathbf{X}^\top\mathbf{X}\mathbf{w}
$$

---

## 6. Naive Bayes — clasificator generativ și liniar

### Definiție și ipoteza „naivă"
Naive Bayes este un **clasificator generativ**: modelează probabilitatea comună $P(X,Y)=P(X\mid Y)P(Y)$.

> **De ce „naiv"?** Pentru că presupune că, **dat fiind clasa** $y$, toate caracteristicile (features) sunt **independente condițional**:
> $$P(x_1,\dots,x_n\mid y) = \prod_{i=1}^n P(x_i\mid y)$$
> (Ipoteza se referă la **caracteristici**, NU la exemple.)

### Regula de clasificare (Bayes)
$$
\hat{y} = \operatorname*{argmax}_{c} P(y=c\mid \mathbf{x})
= \operatorname*{argmax}_{c} \frac{P(y=c)\prod_i P(x_i\mid y=c)}{P(\mathbf{x})}
= \operatorname*{argmax}_{c} P(y=c)\prod_{i=1}^n P(x_i\mid y=c)
$$
($P(\mathbf{x})$ este constantă peste clase ⇒ se ignoră.)

### Gaussian Naive Bayes
Presupunem că fiecare feature, **per clasă**, urmează o distribuție normală:
$$
P(x_i\mid y=c) = \mathcal{N}(x_i;\mu_{ic},\sigma_{ic}^2) = \frac{1}{\sqrt{2\pi\sigma_{ic}^2}}\exp\!\left(-\frac{(x_i-\mu_{ic})^2}{2\sigma_{ic}^2}\right)
$$
Parametrii $\mu_{ic},\sigma_{ic}^2$ se estimează din date (medie și varianță per clasă, per feature).

### Naive Bayes este un clasificator LINIAR
Se poate demonstra (vezi Multinomial NB) că:
$$
h(\mathbf{x}) = \operatorname*{argmax}_y P(y)\prod_i P(x_i\mid y) = \text{sign}(\mathbf{w}^\top\mathbf{x}+b)
$$
unde, pentru NB Multinomial:
$$
[\mathbf{w}]_{\text{feature } i} = \log\theta_{i+} - \log\theta_{i-}, \qquad b = \log\frac{P(+)}{P(-)}
$$
Deci frontiera de decizie învățată este un **hiperplan liniar**.

### Model generativ
Fiindcă modelează $P(X,Y)$, NB poate **genera date noi** prin eșantionare (sampling) din distribuțiile estimate (ex. din Gaussian sau Multinomial).

### Exemplu Gaussian NB pe Iris (petal length)
$P(Y=\text{setosa})=P(Y=\text{virginica})=1/2$. Cu $\mu_{\text{setosa}}\approx5.006$, $\sigma^2\approx0.124$ și $\mu_{\text{virginica}}\approx6.588$, $\sigma^2\approx0.404$, pentru $x=5.5$:
$$
P(Y=\text{setosa}\mid X=5.5) = \frac{\tfrac12 f_{\text{setosa}}(5.5)}{f(5.5)} \approx 0.745 > 0.5 \Rightarrow \text{setosa}
$$

---

## 7. Regresia logistică

### Funcția logistică (sigmoid)
$$
S(x) = \frac{1}{1+e^{-x}} = \frac{e^x}{1+e^x} = \frac12 + \frac12\tanh\!\Big(\frac{x}{2}\Big)
$$
Proprietate de simetrie: $\;1 - S(x) = S(-x)$.

### Derivata sigmoidei (subiect frecvent!)
$$
S'(x) = \frac{e^{-x}}{(1+e^{-x})^2}
= \left(\frac{1}{1+e^{-x}}\right)\!\left(1-\frac{1}{1+e^{-x}}\right)
= \boxed{S(x)\big(1-S(x)\big)}
$$
> **La ce folosim derivata?** La calculul **gradientului** funcției de cost (NLL) prin **regula lanțului**, în antrenarea prin **gradient descent**. Forma $S'=S(1-S)$ se simplifică elegant cu termenii din NLL.

### Modelul (clasificator discriminativ)
Modelează **direct** $P(Y\mid X)$. Cu reparametrizarea $\mathbf{w}=[b,w_1,\dots]$ și $\mathbf{x}=[1,x_1,\dots]$:
$$
P(Y=1\mid\mathbf{x}) = S(\mathbf{w}^\top\mathbf{x}), \qquad
P(Y=0\mid\mathbf{x}) = 1-S(\mathbf{w}^\top\mathbf{x})
$$
Formula compactă (target $y\in\{0,1\}$):
$$
P(Y=y\mid\mathbf{x}) = \big[S(\mathbf{w}^\top\mathbf{x})\big]^y\big[1-S(\mathbf{w}^\top\mathbf{x})\big]^{1-y}
$$

### MLE → Negative Log-Likelihood (cross-entropy)
$$
\hat{\mathbf{w}}_{\text{MLE}} = \operatorname*{argmax}_{\mathbf{w}} \sum_{i=1}^N \Big[y_i\log\hat{y}_i + (1-y_i)\log(1-\hat{y}_i)\Big],
\quad \hat{y}_i = S(\mathbf{w}^\top\mathbf{x}_i)
$$
Minimizând **negativul** ⇒ **NLL / cross-entropy**:
$$
\mathcal{L}(\mathbf{w}) = -\sum_{i=1}^N\Big[y_i\log\hat{y}_i + (1-y_i)\log(1-\hat{y}_i)\Big]
$$
Funcția de log-likelihood pentru LogReg este **concavă** (NLL este convexă) ⇒ are un singur optim global.

### Gradientul (rezultatul elegant)
$$
\frac{\partial \mathcal{L}}{\partial \mathbf{w}} = \frac{1}{N}\sum_{i=1}^N \big(S(\mathbf{w}^\top\mathbf{x}_i) - y_i\big)\mathbf{x}_i
= \frac{1}{N}\sum_i (\hat{y}_i - y_i)\mathbf{x}_i
$$
Update prin gradient descent:
$$
\mathbf{w} \leftarrow \mathbf{w} - \alpha\cdot\frac{1}{N}\sum_i(\hat{y}_i-y_i)\mathbf{x}_i
$$

### MAP → regularizare L2
Prior gaussian pe ponderi $\mathbf{w}\sim\mathcal{N}(0,\sigma^2 I)$. Log-priorul devine:
$$
\log P(\mathbf{w}) = -\frac{1}{2\sigma^2}\mathbf{w}^\top\mathbf{w} + \text{const}
$$
Deci:
$$
\hat{\mathbf{w}}_{\text{MAP}} = \operatorname*{argmax}_{\mathbf{w}} \sum_i\big[y_i\log\hat{y}_i+(1-y_i)\log(1-\hat{y}_i)\big] - \lambda\,\mathbf{w}^\top\mathbf{w},
\qquad \lambda=\frac{1}{2\sigma^2}
$$
> **Insight cheie:** prior gaussian pe ponderi ⇔ **regularizare L2** (weight decay). $\lambda$ este invers proporțional cu varianța priorului. $\lambda$ mic → aproape MLE (overfitting); $\lambda$ mare → margine mai mare între clase, dar risc de underfitting. Valoarea optimă → prin **cross-validation**.

---

## 8. Generativ vs. discriminativ (NB vs. LogReg)

| Criteriu | **Naive Bayes** | **Regresia Logistică** |
|---|---|---|
| Tip model | **Generativ** — modelează $P(X,Y)$ | **Discriminativ** — modelează $P(Y\mid X)$ |
| Poate genera date noi? | Da (sampling din distribuții) | Nu |
| Ipoteza de independență | Da (features indep. condițional de clasă) | Nu este obligatorie |
| Estimare parametri | Mai eficientă (counts / medii-varianțe) | Optimizare iterativă (GD) |
| Date puține | Mai bun | Mai slab |
| Date multe | Mai slab | Mai bun (de obicei clasificator mai bun) |

> Dacă ipotezele Gaussian NB sunt adevărate, atunci asimptotic (când $N\to\infty$) **GNB și LogReg converg către clasificatori identici** (Ng & Jordan, 2002). Ambele sunt clasificatori liniari.

---

## 9. Optimizare

### De ce optimizare?
Căutăm parametrii $\mathbf{w},b$ care **minimizează funcția de cost** (loss). Pentru funcții **convexe** (ex. MSE, NLL logistic) există un singur minim global. Pentru funcții **non-convexe** apar minime locale și „bazine de atracție".

### Metode (de la naiv la modern)

**1. Random Search.** Propune parametri noi aleator în jurul celor curenți; acceptă doar dacă scade loss-ul. Simplu dar ineficient; se poate bloca.

**2. Simulated Annealing.** Ca random search, dar **acceptă uneori soluții mai proaste** cu probabilitate $\exp(-\Delta L/T)$, unde temperatura $T$ scade treptat (cooling). Permite scăparea din minime locale.

**3. Gradient Descent (GD).** Update în direcția opusă gradientului:
$$
\theta \leftarrow \theta - \alpha\,\nabla_\theta L
$$
unde $\alpha$ = learning rate. Pentru regresie liniară (MSE):
$$
\frac{\partial L}{\partial w} = \frac{2}{N}\sum_i (\hat{y}_i - y_i)x_i, \qquad
\frac{\partial L}{\partial b} = \frac{2}{N}\sum_i (\hat{y}_i - y_i)
$$
- *1 epoch* = o trecere completă prin datele de antrenare.
- Probleme: alegerea lui $\alpha$, gradienți care „dispar" (vanishing) sau „explodează" (exploding), nr. de epoci (vezi **EarlyStopping**).

**4. Momentum.** Acumulează o „viteză" (EMA a gradienților) ⇒ accelerează în direcții consistente, atenuează oscilațiile:
$$
v \leftarrow \beta v + (1-\beta)\nabla L, \qquad \theta \leftarrow \theta - \alpha v
$$

**5. RMSProp.** Scalează learning rate-ul **per parametru** cu rădăcina mediei gradienților la pătrat (magnitudinea lor):
$$
s \leftarrow \beta s + (1-\beta)(\nabla L)^2, \qquad \theta \leftarrow \theta - \frac{\alpha}{\sqrt{s}+\epsilon}\nabla L
$$

**6. Adam** = Momentum (first moment $m$) + RMSProp (second moment $v$) + **bias correction**:
$$
m \leftarrow \beta_1 m + (1-\beta_1)\nabla L, \quad v \leftarrow \beta_2 v + (1-\beta_2)(\nabla L)^2
$$
$$
\hat{m}=\frac{m}{1-\beta_1^t}, \quad \hat{v}=\frac{v}{1-\beta_2^t}, \qquad
\theta \leftarrow \theta - \alpha\frac{\hat{m}}{\sqrt{\hat{v}}+\epsilon}
$$
> **De ce bias correction?** La început $m,v$ pornesc de la 0 ⇒ sunt subestimate. Împărțirea la $(1-\beta^t)$ corectează această deviație ca să obținem mediile reale.

**7. AdamW** = Adam cu **weight decay decuplat** (regularizare aplicată separat de gradient): $\theta \leftarrow \theta - \alpha\,\lambda\,\theta$ înainte de update-ul Adam. Util pentru a păstra ponderile mici.

**EMA (Exponential Moving Average):** $s_t = \beta s_{t-1} + (1-\beta)x_t$ — medie care dă greutate mai mare valorilor recente.

---

## 10. Metrici și evaluare

### Matricea de confuzie
|  | Prezis Pozitiv | Prezis Negativ |
|---|---|---|
| **Real Pozitiv** | TP | FN |
| **Real Negativ** | FP | TN |

### Metrici de clasificare
$$
\text{Accuracy} = \frac{TP+TN}{TP+TN+FP+FN}
$$
$$
\text{Precision} = \frac{TP}{TP+FP} \quad(\text{puține false positives})
$$
$$
\text{Recall (TPR, sensitivity)} = \frac{TP}{TP+FN} \quad(\text{puține false negatives})
$$
- **Precision maximă:** prezici un singur pozitiv corect, restul negative.
- **Recall maxim:** prezici totul ca pozitiv.

$$
F_1 = 2\cdot\frac{P\cdot R}{P+R}, \qquad
F_\beta = (1+\beta^2)\cdot\frac{P\cdot R}{\beta^2 P + R}
$$
($\beta=2$ favorizează recall, $\beta=0.5$ favorizează precision.)

### Metrici robuste la dezechilibru de clase (cele mai importante)
$$
\text{Balanced Accuracy} = \frac12\left(\frac{TP}{TP+FN} + \frac{TN}{TN+FP}\right)
$$
$$
\text{MCC} = \frac{TP\cdot TN - FP\cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}} \in [-1,+1]
$$

### Curbe (când clasificatorul dă probabilități)
Variem un prag $\tau$: dacă $p \le \tau$ → clasa 0, altfel → clasa 1.
- **Precision-Recall curve** — precision vs. recall pentru diferite praguri.
- **ROC curve** — TPR vs. FPR, unde $\text{FPR}=\frac{FP}{FP+TN}$.
- **AUC** = probabilitatea ca un clasificator să ordoneze corect o pereche (pozitiv, negativ) aleasă aleator.

### Metrici de regresie
$$
\text{MSE}=\frac1n\sum(y_i-\hat{y}_i)^2, \quad
\text{RMSE}=\sqrt{\text{MSE}}, \quad
\text{MAE}=\frac1n\sum|y_i-\hat{y}_i|
$$
$$
R^2 = 1 - \frac{\sum_i (y_i-\hat{y}_i)^2}{\sum_i (y_i-\bar{y})^2}
$$

### Corelații
$$
\text{Pearson: } \rho_{XY}=\frac{\text{cov}(X,Y)}{\sigma_X\sigma_Y} \qquad
\text{Spearman: Pearson pe rangurile valorilor}
$$
Spearman fără ties: $r_s = 1 - \frac{6\sum d_i^2}{n(n^2-1)}$, $d_i=\text{rank}(x_i)-\text{rank}(y_i)$.

### Cross-validation și incertitudine
- **K-Fold CV:** împărțim datele în $k$ fold-uri; antrenăm pe $k-1$ și testăm pe 1, repetăm. Raportăm media ± deviație.
- **Standard deviation:** $s_N=\sqrt{\frac{1}{N-1}\sum(x_i-\bar{x})^2}$. Regula empirică 68–95–99.7%.
- **Standard error:** $\hat\sigma_{\bar{x}} = \frac{\sigma}{\sqrt{n}}$.
- **Confidence interval (95%):** dacă am repeta experimentul, ~95% din intervale ar conține valoarea reală.
- **Interpretare error bars:** dacă intervalele de încredere **NU se suprapun** → diferența între modele e probabil semnificativă.

> ⚠️ Split corect: **train** (fitting) / **validation** (hyperparametri) / **test** (ascuns, 1-2 evaluări, nu se folosește la ajustarea parametrilor).

---

## 11. Curse of Dimensionality & Manifold Hypothesis

### Blestemul dimensionalității
Pe măsură ce numărul de dimensiuni $d$ crește:
- distanțele dintre puncte **se concentrează** într-un interval foarte îngust (toate punctele devin „la fel de departe");
- distanța medie minimă între puncte **crește**;
- aproape tot spațiul e necesar pentru a găsi cei $k$ vecini ⇒ **k-NN se prăbușește** (vecinii nu mai sunt „similari").

### Ipoteza varietății (Manifold Hypothesis)
Datele reale de mare dimensiune se află de fapt pe o **varietate (manifold) de dimensiune mult mai mică**, scufundată în spațiul de input. De aceea metode de reducere a dimensionalității (PCA, MDS, t-SNE) funcționează — ex. „swiss roll" 3D care poate fi desfășurat în 2D.

---

## 12. Formule esențiale (cheat sheet)

| Concept | Formulă |
|---|---|
| Bayes | $P(A\mid B)=\frac{P(A)P(B\mid A)}{P(B)}$ |
| MLE (Bernoulli) | $\hat\theta=\frac{c}{N}$ |
| MAP (Beta-Binomial) | $\hat\theta=\frac{c+\alpha-1}{N+\alpha+\beta-2}$ |
| MAP = | MLE + log-prior |
| OLS | $\hat{\mathbf{w}}=(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$ |
| MSE | $\frac1N\sum(y_i-\mathbf{x}_i^\top\mathbf{w})^2$ |
| Sigmoid | $S(x)=\frac{1}{1+e^{-x}}$ |
| Derivata sigmoid | $S'(x)=S(x)(1-S(x))$ |
| NLL (cross-entropy) | $-\sum_i[y_i\log\hat{y}_i+(1-y_i)\log(1-\hat{y}_i)]$ |
| Gradient LogReg | $\frac1N\sum(\hat{y}_i-y_i)\mathbf{x}_i$ |
| NB (linear) | $\hat{y}=\text{sign}(\mathbf{w}^\top\mathbf{x}+b)$ |
| Gaussian PDF | $\frac{1}{\sigma\sqrt{2\pi}}e^{-(x-\mu)^2/2\sigma^2}$ |
| Precision / Recall | $\frac{TP}{TP+FP}$ / $\frac{TP}{TP+FN}$ |
| $F_1$ | $2\frac{PR}{P+R}$ |
| $R^2$ | $1-\frac{\sum(y_i-\hat{y}_i)^2}{\sum(y_i-\bar{y})^2}$ |
| GD update | $\theta\leftarrow\theta-\alpha\nabla L$ |

---

## 13. Întrebări grilă de antrenament + răspunsuri

**1. De ce este algoritmul Naive Bayes „naiv"?**
- a) pentru că modelează probabilități și nu un hiperplan de separare
- b) **pentru că tratează caracteristicile ca fiind eșantionate condiționat independent** ✅
- c) pentru că tratează exemplele ca fiind eșantionate condiționat independent

*Explicație:* ipoteza de independență se referă la **caracteristici** (features), dat fiind clasa: $P(x_1,\dots,x_n\mid y)=\prod_i P(x_i\mid y)$. (a) e fals — NB chiar modelează probabilități; (c) e fals — vorbim de caracteristici, nu de exemple.

**2. La ce folosim conjugata a priori?**
- a) estimarea verosimilității maxime (MLE)
- b) **estimarea maximului a posteriori (MAP)** ✅
- c) estimarea funcției de cost de la regresia liniară

*Explicație:* conjugata e aleasă ca posteriorul să aibă aceeași formă funcțională ca priorul, simplificând calculul MAP (ex. prior Beta + likelihood Bernoulli → posterior Beta).

**3. Selectați un clasificator liniar:**
- a) Regresia Liniară
- b) **Regresia Logistică** ✅
- c) K-NN

*Explicație:* LogReg separă clasele printr-un hiperplan (decizia depinde de semnul lui $\mathbf{w}^\top\mathbf{x}$). Regresia liniară produce valori continue (nu e clasificator); K-NN e non-liniar, bazat pe distanțe. *(Și Naive Bayes este liniar!)*

**4. Ce modelăm cu o distribuție categorială?**
- a) probabilitatea de a vedea un nr. de apariții ale unui element dintr-o categorie, după N evenimente
- b) **probabilitatea de a vedea un nr. de apariții ale unui element dintr-o categorie, după 1 eveniment** ✅
- c) altceva

*Explicație:* categoriala generalizează Bernoulli la $K$ categorii și modelează **un singur** trial. Pentru $N$ evenimente → multinomiala.

**5. Care funcție de cost este potrivită pentru regresia liniară?**
- a) **MSE / Negative log-likelihood gaussian** ✅
- b) Cross-entropy
- c) Hinge loss

**6. Regresia logistică este un model:**
- a) generativ
- b) **discriminativ** ✅ (modelează direct $P(Y\mid X)$)

**7. Derivata funcției sigmoide $S(x)$ este:**
- a) $S(x)$
- b) **$S(x)(1-S(x))$** ✅
- c) $1-S(x)$

**8. Prior gaussian pe ponderi în regresia logistică este echivalent cu:**
- a) **regularizare L2 (weight decay)** ✅
- b) regularizare L1
- c) dropout

---

## 14. Subiecte deschise rezolvate (în stilul examenului)

### B. De ce LogReg folosește NLL și regresia liniară MSE?

**Regresia liniară + MSE.** Presupunem target distribuit normal în jurul predicției:
$$y_i = \mathbf{w}^\top\mathbf{x}_i + \epsilon, \quad \epsilon\sim\mathcal{N}(0,\sigma^2)$$
Maximizarea log-likelihood-ului acestui model gaussian ⇔ minimizarea MSE:
$$\mathcal{L}(\mathbf{w}) = \frac1N\sum_i (y_i-\mathbf{w}^\top\mathbf{x}_i)^2$$
*Situație potrivită:* prezicerea prețului unei case în funcție de suprafață — output **continuu**, erori simetrice.

**Regresia logistică + NLL.** Output e probabilitate prin sigmoid, $y_i\in\{0,1\}$:
$$P(y_i=1\mid\mathbf{x}_i)=S(\mathbf{w}^\top\mathbf{x}_i)$$
Maximizarea log-likelihood-ului unui model Bernoulli ⇒ NLL:
$$\mathcal{L}(\mathbf{w}) = -\sum_i\big[y_i\log S(\mathbf{w}^\top\mathbf{x}_i)+(1-y_i)\log(1-S(\mathbf{w}^\top\mathbf{x}_i))\big]$$
*Situație potrivită:* clasificarea email-urilor spam / non-spam — output **binar**.

**Diferențe:**

| Criteriu | Regresia Liniară | Regresia Logistică |
|---|---|---|
| Output | valoare continuă $\in\mathbb{R}$ | probabilitate $\in(0,1)$ |
| Funcție de activare | identitate | sigmoid $S(x)$ |
| Task | regresie | clasificare binară |
| Funcție de cost | MSE | Negative Log-Likelihood |
| Presupunere statistică | zgomot gaussian | distribuție Bernoulli |

---

### C. Naive Bayes cu distribuție normală — funcționare + exemplu numeric

**Ipoteze:**
1. Independența condiționată a feature-urilor față de clasă: $P(x_1,\dots,x_n\mid y)=\prod_i P(x_i\mid y)$.
2. Distribuție normală pentru fiecare feature, per clasă: $P(x_i\mid y=c)=\mathcal{N}(x_i;\mu_{ic},\sigma_{ic}^2)$.

**Clasificare exemplu nou** (Bayes, $P(\mathbf{x})$ constant):
$$\hat{y}=\operatorname*{argmax}_c P(y=c)\prod_{i=1}^n \mathcal{N}(x_i;\mu_{ic},\sigma_{ic}^2)$$

**Exemplu fictiv:** prezicem dacă plouă (clasa 1) sau nu (clasa 0) după temperatură (°C) și umiditate (%).

| Temperatură | Umiditate | Clasă |
|---|---|---|
| 15 | 80 | 1 (ploaie) |
| 18 | 85 | 1 |
| 12 | 90 | 1 |
| 25 | 40 | 0 (fără ploaie) |
| 28 | 35 | 0 |
| 30 | 30 | 0 |

Parametri estimați ($P(y=0)=P(y=1)=0.5$):

| Parametru | Clasa 1 | Clasa 0 |
|---|---|---|
| $\mu_{\text{temp}}$ | 15.0 | 27.67 |
| $\sigma^2_{\text{temp}}$ | 9.0 | 6.33 |
| $\mu_{\text{umid}}$ | 85.0 | 35.0 |
| $\sigma^2_{\text{umid}}$ | 25.0 | 25.0 |

Exemplu nou: $x=(\text{Temp}=14,\text{Umiditate}=82)$.
$$P(T=14\mid y=1)=\mathcal{N}(14;15,9)\approx 0.1258, \quad P(U=82\mid y=1)=\mathcal{N}(82;85,25)\approx 0.0667$$
$$\text{Score}(y=1)=0.5\times0.1258\times0.0667\approx 0.0042$$
$$P(T=14\mid y=0)\approx 6.25\times10^{-8},\ P(U=82\mid y=0)\approx 0 \Rightarrow \text{Score}(y=0)\approx 0$$
**Concluzie:** $\text{Score}(y=1)\gg\text{Score}(y=0)$ ⇒ exemplul e clasificat ca **Clasa 1 (ploaie)**.

---

### D. Derivata funcției logistice + utilizare

$$S(x)=\frac{1}{1+e^{-x}}$$
Aplicând regula câtului (sau forma cu $e^x$):
$$S'(x)=\frac{e^{-x}}{(1+e^{-x})^2}=\frac{1}{1+e^{-x}}\cdot\frac{e^{-x}}{1+e^{-x}}=S(x)\big(1-S(x)\big)$$

**Utilizare în regresia logistică:** derivata apare în calculul **gradientului NLL** prin regula lanțului. Proprietatea $S'=S(1-S)$ se simplifică elegant și conduce la:
$$\frac{\partial\mathcal{L}}{\partial\mathbf{w}}=\frac1N\sum_i\big(S(\mathbf{w}^\top\mathbf{x}_i)-y_i\big)\mathbf{x}_i$$
folosit în regula de update a **gradient descent**:
$$\mathbf{w}\leftarrow\mathbf{w}-\alpha\cdot\frac1N\sum_i(\hat{y}_i-y_i)\mathbf{x}_i$$

---

### Exercițiu suplimentar: derivă MLE pentru Bernoulli (de antrenament)

Dat $D=\{x_1,\dots,x_N\}$ cu $x_i\sim\text{Bernoulli}(\theta)$:
1. $\ell(\theta)=\sum_i[x_i\log\theta+(1-x_i)\log(1-\theta)]=c\log\theta+(N-c)\log(1-\theta)$
2. $\frac{d\ell}{d\theta}=\frac{c}{\theta}-\frac{N-c}{1-\theta}=0 \Rightarrow c(1-\theta)=(N-c)\theta \Rightarrow \hat\theta=\frac{c}{N}$
3. Derivata a doua $-\frac{c}{\theta^2}-\frac{N-c}{(1-\theta)^2}<0$ ⇒ maxim. ✓

---

## 15. PyTorch — pipeline de antrenare

> Sursă: `Labs/Lab11/.../1_1_Neural_network_basics.ipynb`, `Pytorch_Tutorial.ipynb`, `3_1_Optimisation_and_training.ipynb`, `Lab_12.ipynb`

### Concepte de bază

**Tensori** — structura fundamentală PyTorch. Au `shape`, `dtype`, `device` (CPU/GPU). Tot ce intră/iese din model (input, output, parametri) este tensor.

**Model (`nn.Module`)** — se definește o clasă care moștenește `nn.Module`:
- `__init__`: definește layerele (`nn.Linear`, `nn.Conv2d`, `nn.ReLU`, etc.)
- `forward(x)`: definește cum curg datele prin rețea (forward pass)

**Loss function** — măsoară eroarea. Exemple:
- `nn.CrossEntropyLoss()` — clasificare multi-clasă
- `nn.MSELoss()` — regresie

**Optimizer** — actualizează parametrii. Exemple: `optim.SGD(...)`, `optim.Adam(...)`.

**DataLoader** — împarte datele în batch-uri, opțional cu `shuffle=True` la antrenare.

### Split-ul datelor (important!)

| Set | Rol |
|---|---|
| **Train** | fitting — modelul învață parametrii |
| **Validation** | tuning hyperparametri, early stopping |
| **Test** | evaluare finală, ascuns, 1–2 rulări |

> Test set-ul **nu** trebuie folosit pentru a ajusta parametri (nici manual, nici automat).

### Ciclul de antrenare (training loop)

```python
model.train()                    # mod antrenare
optimizer.zero_grad()            # resetează gradientii acumulați
output = model(input)            # forward pass
loss = loss_fn(output, target)   # calculează eroarea
loss.backward()                  # backpropagation (gradientul în .grad)
optimizer.step()                 # actualizează parametrii
```

| Instrucțiune | Rol |
|---|---|
| `model.train()` | Pune modelul în mod antrenare. **Dropout** maschează neuroni aleator; **BatchNorm** folosește statisticile mini-batch-ului curent. Fără acest apel, aceste layere se comportă ca la inferență. |
| `optimizer.zero_grad()` | Resetează gradientii din iterația anterioară. PyTorch **acumulează** gradientii la fiecare `backward()` — dacă nu resetezi, se adună incorect între batch-uri. |
| `output = model(input)` | **Forward pass**: datele trec prin toate layerele → predicții (logits sau probabilități). |
| `loss = loss_fn(output, target)` | Funcția de cost între predicții și etichete reale. |
| `loss.backward()` | **Backward pass**: calculează $\nabla_\theta L$ prin regula lanțului. Gradientii se stochează în `.grad` al fiecărui parametru. |
| `optimizer.step()` | Actualizează parametrii: ex. SGD $\theta \leftarrow \theta - \alpha\nabla L$; Adam adaugă momentum și scalare adaptivă. |

### Evaluare / testare

```python
model.eval()                     # mod evaluare (NU train)
with torch.no_grad():            # fără graf de computație
    output = model(input)
    loss = loss_fn(output, target)
```

| Modificare față de antrenare | De ce |
|---|---|
| `model.eval()` în loc de `model.train()` | Dezactivează Dropout (toți neuronii activi); BatchNorm folosește statisticile **globale** acumulate în antrenare. Fără acest apel, rezultatele sunt nedeterministe și incorecte. |
| `torch.no_grad()` | Nu construiește graful de computație → economisește memorie, accelerează inferența. La evaluare nu avem nevoie de gradienti. |
| **Elimină** `zero_grad()`, `backward()`, `step()` | Parametrii modelului nu se actualizează la evaluare. |

### Early stopping (Lab 3.1)

În loc să fixăm numărul de epoci, oprim antrenarea dacă **validation loss** nu se îmbunătățește timp de `patience` epoci consecutive. Previne overfitting-ul.

### Overfitting — cum îl recunoști

- Training loss scade continuu
- Validation loss scade la început, apoi **se oprește sau crește**
- Dacă train ↓ dar val ↑ → modelul **memorează** datele de antrenare, nu generalizează

### Arhitectura CNN în PyTorch (Lab 2.1 — Conv2D, analog pentru examen)

```python
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, kernel_size=3, stride=1, padding=1)
        self.act1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        self.flat = nn.Flatten()
        self.fc1 = nn.Linear(6*8*8, 120)

    def forward(self, x):
        x = self.act1(self.conv1(x))   # conv + activare
        x = self.pool1(x)              # pooling
        x = self.flat(x)               # vector 1D
        x = self.fc1(x)
        return x
```

**Layere fără parametri antrenabili:** ReLU, MaxPooling, Flatten.

**Layere cu parametri:** Conv (weights + bias), Linear (weights + bias).

---

## 16. CNN 1D — arhitecturi și calcule (examen Ciprian)

> Sursă examen: `Model ML Ciprian.pdf` / `Examen_ML_Ciprian.pdf`
> Teorie de bază CNN: `Labs/.../2_1_Building_a_CNN.ipynb`, `Pytorch_Tutorial.ipynb`
> Context text/secvențe: `Labs/Lab11 + text embeddings/` (embeddings + SeparableConv1D în Keras)

### De la Conv2D (imagini) la Conv1D (secvențe)

În laboratoare, CNN-urile folosesc **Conv2D** pe imagini $(C \times H \times W)$. La examen apare **Conv1D** pe **secvențe de embeddinguri** — același principiu, dar filtrul alunecă pe **o singură dimensiune** (lungimea secvenței).

| Conv2D (imagine) | Conv1D (secvență text) |
|---|---|
| Input: $C_{in} \times H \times W$ | Input: $C_{in} \times L$ (canale × lungime) |
| Kernel: $k \times k$ pe spațiu 2D | Kernel: $k$ pe axa temporală |
| Filtrează pattern-uri spațiale | Filtrează pattern-uri locale în secvență (ex. trigrame) |

**Exemplu examen:** secvență de 10 cuvinte, fiecare cu embedding de dimensiune 50 → input **$50 \times 10$** (50 canale, lungime 10).

### Concepte cheie

**Kernel 1D de dimensiune $k$:** un filtru care alunecă de-a lungul secvenței. La fiecare poziție operează pe $k$ elemente consecutive. Dacă fiecare element are embedding de dimensiune $C_{in}$, kernelul are forma $k \times C_{in}$ și produce un scalar (produs scalar cu fereastra curentă). Repetat pentru toate pozițiile → vector de activări.

**Stride ($s$):** cu câte poziții se deplasează kernelul. Cu $s=1$ → lungime maximă a output-ului, fără pierdere de granularitate.

**Padding ($p$):** adaugă valori zero la capetele secvenței înainte de convoluție.
- $p=0$: convoluția se aplică doar unde kernelul „încape" complet; lungimea scade cu $k-1$.
- $p=1$ (cu $k=3$): se adaugă câte un zero la fiecare capăt → lungimea se păstrează.

### Formule de dimensiune

**Convoluție 1D:**
$$
L_{\text{out}} = \left\lfloor \frac{L_{\text{in}} + 2p - k}{s} \right\rfloor + 1
$$

**MaxPooling 1D** (fără padding, în PyTorch):
$$
L_{\text{out}} = \left\lfloor \frac{L_{\text{in}} - k_{\text{pool}}}{s_{\text{pool}}} \right\rfloor + 1
$$

**Parametri antrenabili:**
- **Conv1D:** $\text{params} = C_{\text{out}} \times (C_{\text{in}} \times k + 1)$ — `+1` = bias per canal de ieșire
- **Linear:** $\text{params} = \text{in\_features} \times \text{out\_features} + \text{out\_features}$

### Arhitectura din examen (rezolvată pas cu pas)

```
Input:           50 × 10
Layer 1  Conv1D: 64 × 10   (in=50, out=64, k=3, s=1, p=1)  → ⌊(10+2−3)/1⌋+1 = 10
Layer 2  ReLU:    64 × 10
Layer 3  MaxPool: 64 × 5    (k=2, s=2)                     → ⌊(10−2)/2⌋+1 = 5
Layer 4  Conv1D: 128 × 5    (in=64, out=128, k=3, s=1, p=1) → ⌊(5+2−3)/1⌋+1 = 5
Layer 5  ReLU:    128 × 5
Layer 6  MaxPool: 128 × 2    (k=2, s=2)                     → ⌊(5−2)/2⌋+1 = 2
Layer 7  Flatten: 256        (128 × 2)
Layer 8  Linear:  64         (256 → 64)
Layer 9  ReLU:    64
Layer 10 Linear:  3          (64 → 3 clase)
```

### Număr parametri

| Layer | Calcul | Parametri |
|---|---|---|
| Conv1D (L1) | $64 \times (50 \times 3 + 1)$ | 9,664 |
| Conv1D (L4) | $128 \times (64 \times 3 + 1)$ | 24,704 |
| Linear (L8) | $64 \times 256 + 64$ | 16,448 |
| Linear (L10) | $3 \times 64 + 3$ | 195 |
| **Total** | | **51,011** |

### Efectul eliminării padding-ului ($p=0$)

| Layer | Calcul (fără padding) | Output |
|---|---|---|
| Input | — | 50 × 10 |
| Conv1D L1 | $(10-3)/1+1=8$ | 64 × 8 |
| Pool L3 | $(8-2)/2+1=4$ | 64 × 4 |
| Conv1D L4 | $(4-3)/1+1=2$ | 128 × 2 |
| Pool L6 | $(2-2)/2+1=1$ | 128 × 1 |
| Flatten | $128 \times 1$ | **128** |

**Consecințe:**
1. Flatten devine 128, nu 256 → **Layer 8** trebuie `Linear(128, 64)` în loc de `Linear(256, 64)`.
2. Capetele secvenței sunt sub-reprezentate (participă la mai puține convoluții).
3. Secvențe scurte pot deveni prea mici după mai multe convoluții → pierdere de informație.

### Modificare input: lungime 20, embeddings 100

| Layer | Calcul | Output |
|---|---|---|
| Input | — | 100 × 20 |
| Conv1D L1 | $(20+2-3)/1+1=20$ | 64 × 20 |
| Pool L3 | $(20-2)/2+1=10$ | 64 × 10 |
| Conv1D L4 | $(10+2-3)/1+1=10$ | 128 × 10 |
| Pool L6 | $(10-2)/2+1=5$ | 128 × 5 |
| Flatten | $128 \times 5$ | **640** |

**Modificări necesare în cod:**
1. `Conv1d(in_channels=100, ...)` — era 50
2. `Linear(in_features=640, out_features=64)` — era 256 ($128 \times 2$)
3. Restul layerelor rămân la fel.

### Subiect deschis rezolvat: ciclul PyTorch (0.5p)

Vezi secțiunea [15](#15-pytorch--pipeline-de-antrenare) pentru explicații detaliate. Rezumat pentru examen:

**a) Rolul fiecărei instrucțiuni:**
- `model.train()` → mod antrenare (Dropout activ, BatchNorm pe batch curent)
- `optimizer.zero_grad()` → resetează gradientii acumulați
- `output = model(input)` → forward pass
- `loss = loss_fn(output, target)` → funcție de cost
- `loss.backward()` → backpropagation, gradient în `.grad`
- `optimizer.step()` → update parametri

**b) La evaluare:**
1. `model.eval()` + `torch.no_grad()`
2. Elimină `zero_grad()`, `backward()`, `step()`

### Analogie Conv2D din laborator → Conv1D la examen

Din `2_1_Building_a_CNN.ipynb`, pentru CIFAR10 ($3 \times 32 \times 32$):
```
conv1: 3→6 canale, k=3, p=1, s=1  →  6×32×32  (păstrează dimensiunea)
pool1: k=2, s=2                    →  6×16×16  (înjumătățește)
conv2: 6→6, k=3, p=1               →  6×16×16
pool2: k=2, s=2                    →  6×8×8
flatten                            →  6×8×8 = 384
```

La examen, același raționament pe **o singură dimensiune spațială** (lungimea secvenței), cu notația $(C_{out} \times L)$.

### Întrebări grilă suplimentare (CNN / PyTorch)

**1. Care layere NU au parametri antrenabili?**
- a) Conv1D și Linear
- b) **ReLU și MaxPooling** ✅
- c) Flatten și Linear

**2. De ce e necesar `optimizer.zero_grad()`?**
- a) Pentru a salva modelul
- b) **Pentru că PyTorch acumulează gradientii și trebuie resetat între batch-uri** ✅
- c) Pentru a activa Dropout

**3. La evaluare, ce folosim în loc de `model.train()`?**
- a) `model.stop()`
- b) **`model.eval()`** ✅
- c) `model.test()`

**4. Cu $k=3$, $p=1$, $s=1$, lungimea output-ului față de input este:**
- a) cu 2 mai mică
- b) **aceeași** ✅
- c) dublă

**5. Formula parametrilor pentru Conv1D cu bias:**
- a) $C_{out} \times C_{in} \times k$
- b) **$C_{out} \times (C_{in} \times k + 1)$** ✅
- c) $(C_{in} + C_{out}) \times k$

---

## Recomandări finale de învățat pe de rost

1. **Bayes** + ce e prior/likelihood/posterior/marginal.
2. **MLE Bernoulli** = $c/N$ (cu derivarea completă).
3. **MAP = MLE + prior**; conjugata folosește MAP; Beta↔Binomial.
4. **OLS:** $\hat{\mathbf{w}}=(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$; MSE ⇔ MLE gaussian.
5. **Naive Bayes:** ipoteza de independență, regula Bayes, este liniar și generativ; exemplu Gaussian numeric.
6. **Sigmoid + derivata** $S'=S(1-S)$; **NLL**; **gradient** $\frac1N\sum(\hat{y}-y)\mathbf{x}$.
7. **MAP LogReg ⇔ regularizare L2.**
8. **NB vs LogReg:** generativ vs discriminativ; tabelul de diferențe.
9. **Categorială (1 eveniment) vs Multinomială (N evenimente).**
10. **Metrici:** precision, recall, $F_1$, balanced accuracy, MCC, $R^2$.
11. **PyTorch training loop:** `train()` → `zero_grad()` → forward → loss → `backward()` → `step()`.
12. **PyTorch eval:** `eval()` + `no_grad()`; fără update de parametri.
13. **Conv1D:** $L_{out}=\lfloor(L_{in}+2p-k)/s\rfloor+1$; params $=C_{out}(C_{in}k+1)$.
14. **Arhitectura CNN 1D din examen:** urmărește dimensiunile layer cu layer; știi ce se schimbă când modifici input-ul sau elimini padding-ul.
