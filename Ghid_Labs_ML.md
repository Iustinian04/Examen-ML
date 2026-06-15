# Ghid complet — Laboratoare ML (Labs/)

> Sinteză a noțiunilor teoretice și practice din toate laboratoarele din `Labs/`.
> Complementar cu `Ghid_Examen_ML.md` (curs Sergiu + examene).
>
> **Sursă:** 60+ notebook-uri parcurse; teoria din celule markdown + concepte din cod.

---

## Cuprins

| Lab | Temă principală |
|-----|-----------------|
| [Lab 1](#lab-1--python-și-metrici-de-bază) | Python, accuracy, precision, recall, MSE, MAE |
| [Lab 2](#lab-2--numpy-matplotlib-și-eda) | NumPy, broadcasting, Matplotlib, sigmoid, hiperplan |
| [Lab 3](#lab-3--clustering-k-means) | K-Means, WCSS, elbow, silhouette |
| [Lab 4](#lab-4--clustering-dbscan) | DBSCAN, eps, min_samples, outliers |
| [Lab 5](#lab-5--k-nn) | K-Nearest Neighbors, distanțe L1/L2 |
| [Lab 6](#lab-6--naive-bayes) | Naive Bayes pe MNIST, discretizare |
| [Lab 8](#lab-8--svm-și-bag-of-words) | BoW, SVM, kernel, multi-class |
| [Lab 9](#lab-9--regresia-liniară) | LR, OLS, polinomial, ridge/lasso |
| [Lab 10](#lab-10--perceptron-și-mlp) | Perceptron, MLP, softmax, CrossEntropy |
| [Lab 11](#lab-11--deep-learning-pytorch) | PyTorch, CNN, transfer learning, optimizare |
| [Lab 11+](#lab-11--text-embeddings) | TF-IDF, word embeddings, transformers |
| [Lab 12](#lab-12--segmentare-semantică) | U-Net, Dice loss, metrici segmentare |
| [Lab 13](#lab-13--object-detection-yolo) | YOLO, detectare obiecte |
| [Tabel comparativ](#tabel-comparativ-algoritmi) | Supervizat vs nesupervizat, liniar vs neliniar |
| [Checklist final](#checklist-ce-trebuie-să-știi) | Pregătire examen + proiect |

---

## Lab 1 — Python și metrici de bază

**Fișiere:** `Laborator 1.ipynb`

### Python esențial pentru ML
- **Tipuri:** `int`, `float`, `bool`, `str`, `list`, `dict`, `set`, `tuple`
- **List comprehensions:** `[x**2 for x in nums if x % 2 == 0]`
- **Funcții:** `def`, argumente cu valori implicite
- **Clase:** `self`, fără specificatori de acces (public by default)

### Metrici introduse (fundamentale pentru tot cursul)

| Metrică | Formulă | Când |
|---------|---------|------|
| **Accuracy** | $\frac{\sum_i [y_{\text{pred}_i} = y_{\text{true}_i}]}{n}$ | clasificare generală |
| **Precision** | $\frac{tp}{tp+fp}$ | puține false positives |
| **Recall** | $\frac{tp}{tp+fn}$ | puține false negatives |
| **MSE** | $\frac{1}{n}\sum(y_{\text{pred}}-y_{\text{true}})^2$ | regresie |
| **MAE** | $\frac{1}{n}\sum|y_{\text{pred}}-y_{\text{true}}|$ | regresie, robust la outliers |

**Terminologie:** tp = true positive, fp = false positive, fn = false negative.

---

## Lab 2 — NumPy, Matplotlib și EDA

**Fișiere:** `Laborator 2.ipynb`, `Numpy_Linear_Algebra_EDA_tutorial.ipynb`, `Numpy_extra_tutorial.ipynb`

### NumPy — de știut pe de rost

**Array-uri:**
```python
a = np.array([1, 2, 3])           # shape (3,)
b = np.array([[1,2,3], [4,5,6]])  # shape (2, 3)
a.shape, a.dtype, a[0], b[0, 2]
```

**Slicing:** `arr[:, 0:3]` — atenție: slice-ul e o **vedere** (view), modificarea lui modifică array-ul original. Copiază cu `.copy()` dacă nu vrei asta.

**Indexare avansată:**
- Vector de indici: `arr[[0, 2, 4]]`
- Mască booleană: `arr[arr > 5]`

**Operații:**
- Element-wise: `a * b`, `a + b`
- Produs scalar (dot): `np.dot(a, b)` sau `a @ b`
- Pe axe: `arr.sum(axis=0)`, `arr.mean(axis=1)`, `np.std(images_array)`

**Broadcasting** — reguli:
1. Vectorul mai mic se extinde cu dimensiuni de lungime 1
2. Compatibilitate pe fiecare dimensiune: aceeași lungime SAU una are lungime 1
3. Vectorul cu dimensiune 1 se „copiază" de-a lungul acelei dimensiuni

### Matplotlib
- `plt.plot(x, y)` — grafic linie
- `plt.scatter(x, y)` — puncte
- `plt.imshow(image, cmap='gray')` — imagini
- Subploturi: `fig, axs = plt.subplots(2, 4)`

### Legături cu ML
- **Sigmoid:** de plotat ca exercițiu
- **Hiperplan:** $x \cdot w_1 + y \cdot w_2 + b = 0$ → rearanjare pentru plot
- **Normalizare imagini:** `(img - mean) / std`
- **Operații pe imagini:** slicing, sumă pixeli, imagine medie

---

## Lab 3 — Clustering K-Means

**Fișiere:** `0_kmeans_tutorial_exercises.ipynb`, `1_kmeans_notebook.ipynb`, `6_practical-k-means-syntethic.ipynb`, `5_practical-k-means-cancer-gene-expression.ipynb`

### Tip: învățare **nesupervizată** (fără etichete)

### Algoritm K-Means
1. **Inițializare:** alege aleator $K$ centroizi
2. **Atribuire:** fiecare punct → cel mai apropiat centroid (distanță euclidiană)
3. **Actualizare:** centroid = media punctelor din cluster
4. **Repetă** 2–3 până la convergență (centroizii nu se mai schimbă)

### Obiectiv minimizat
**WCSS** (Within-Cluster Sum of Squares / inertia):
$$\text{WCSS} = \sum_{k=1}^{K} \sum_{x \in C_k} \|x - \mu_k\|^2$$

În sklearn: `kmeans.inertia_`

### Alegerea lui $K$

| Metodă | Idee |
|--------|------|
| **Elbow method** | Plot WCSS vs $K$; „cotul" unde scăderea încetinește |
| **Silhouette score** | Măsoară cât de bine e un punct în clusterul său vs. altele; $\in [-1, 1]$, mai mare = mai bine |
| **ARI** (Adjusted Rand Index) | Compară clustering cu etichete reale (când le ai) |

### Limitări K-Means
- Trebuie să specifici $K$ în avans
- Sensibil la **inițializarea** centroizilor (`n_init`, K-Means++)
- Presupune clustere **sferice** de dimensiuni similare
- **Scalarea axelor contează** — normalizare înainte de clustering
- Nu converge întotdeauna la optimul global

### Aplicații din lab
- Clustering gene (TCGA) cu pipeline: PCA + K-Means
- Compresie culoare imagini (K culori = K clustere în spațiul RGB)

---

## Lab 4 — Clustering DBSCAN

**Fișiere:** `tutorial_dbscan.ipynb`, `dbscan-vs-k-means-visualizing-the-difference.ipynb`

### Tip: învățare **nesupervizată**, bazată pe **densitate**

### Algoritm DBSCAN
Parametri:
- **`eps`** — raza de vecinătate
- **`min_samples`** — nr. minim de puncte pentru a forma un cluster dens

Tipuri de puncte:
| Tip | Definiție |
|-----|-----------|
| **Core point** | ≥ `min_samples` vecini în raza `eps` |
| **Border point** | în vecinătatea unui core point, dar nu e core |
| **Noise / outlier** | nici core, nici border → etichetă **-1** |

### Pași
1. Alege un punct neetichetat
2. Dacă e core → formează cluster nou, expandează la vecini
3. Repetă până toate punctele sunt etichetate sau marcate noise

### DBSCAN vs K-Means

| | K-Means | DBSCAN |
|---|---------|--------|
| Nr. clustere | trebuie specificat $K$ | automat (din densitate) |
| Formă clustere | sferice | **arbitrară** (lună, cerc) |
| Outliers | nu detectează | detectează (eticheta -1) |
| Parametri | $K$ | `eps`, `min_samples` |
| Eșuează pe | forme complexe | diferențe mari de densitate |

### Tuning `eps`
- `eps` prea mic → totul e outlier (-1)
- `eps` prea mare → un singur cluster
- **K-distance graph:** plot distanța la al $k$-lea vecin; „cotul" sugerează `eps`
- Regulă practică: `min_samples ≈ 2 × număr_features`

### Normalizare
Pe date reale (ex. Heart Disease): **StandardScaler** înainte de DBSCAN/K-Means îmbunătățește rezultatele.

---

## Lab 5 — K-NN

**Fișiere:** `Laborator5_KNN_MNIST_Complet.ipynb`, `tutorial_knn.ipynb`

### Tip: învățare **supervizată**, algoritm **lazy** (non-parametric)

### Algoritm
1. Calculează distanța de la punctul test la **toate** exemplele de antrenare
2. Selectează cei **k** vecini cei mai apropiați
3. **Clasificare:** vot majoritar al etichetelor vecinilor
4. **Regresie:** media valorilor vecinilor

### Distanțe

| Metrică | Formulă | sklearn |
|---------|---------|---------|
| **Euclidiană (L2)** | $\sqrt{\sum_i (x_i - y_i)^2}$ | `metric='l2'` (default) |
| **Manhattan (L1)** | $\sum_i |x_i - y_i|$ | `metric='l1'` |

### Alegerea lui $k$
- $k=1$ (1-NN): frontiere de decizie complexe, „insule", overfitting
- $k$ mare: decizii mai smooth, zone de egalitate
- $k$ impar (clasificare binară) → evită egalitatea voturilor

### MNIST în lab
- 28×28 = **784 features** per imagine
- Subset: 1000 train, 500 test
- Acuratețe ~89.8% cu k=3, L2
- **Confusion matrix:** $c_{ij}$ = câte exemple din clasa $i$ clasificate ca $j$

### Limitări
- Cost computațional **ridicat** la inferență ($O(n \cdot d)$ per query)
- Sensibil la **curse of dimensionality**
- Necesită **normalizare** a datelor
- Sensibil la features irelevante

---

## Lab 6 — Naive Bayes

**Fișiere:** `Laborator_6_Teorie_Naive_Bayes.ipynb`, `tutorial_naive_bayes.ipynb`

### Tip: clasificator **generativ**, **probabilistic**, **liniar**

### Regula de clasificare
$$C^* = \arg\max_{i} \left[ \sum_{j=1}^{784} \log P(X_j = x_j \mid c = i) + \log P(c = i) \right]$$

- Folosim **log** pentru stabilitate numerică (produs → sumă)
- $P(c=i)$ = probabilitate a priori (frecvența clasei $i$ în train)
- $P(X_j = x_j \mid c = i)$ = probabilitatea valorii pixelului $j$ dată clasa $i$

### Ipoteza „naivă"
Caracteristicile sunt **independente condițional** de clasă:
$$P(X_1, \ldots, X_{784} \mid c) = \prod_j P(X_j \mid c)$$

### Discretizare (lab MNIST)
Pixelii au valori $\{0, \ldots, 255\}$ — prea multe pentru estimare directă.

**Soluție:** partiționare în 4 intervale:
- $[0, 63]$, $[64, 127]$, $[128, 191]$, $[192, 255]$

Matricea $M$ cu $M_{ijk} = P(a_k \leq X_j \leq b_k \mid c = i)$:
- 10 clase × 784 pixeli × 4 intervale
- $\sum_k M_{ijk} = 1$ pentru fiecare $(i, j)$
- Adaugă **smoothing** $10^{-9}$ pentru a evita $\log(0)$

### Variante Naive Bayes

| Variantă | Date | Presupunere |
|----------|------|-------------|
| **Gaussian NB** | continue | $P(x_j \mid c) = \mathcal{N}(\mu_{jc}, \sigma_{jc}^2)$ |
| **Multinomial NB** | discrete (counts) | frecvențe cuvinte |
| **Bernoulli NB** | binare (0/1) | prezență/absență feature |

### Avantaje / dezavantaje
- (+) Rapid la antrenare și predicție
- (+) Funcționează bine cu date puține
- (+) Clasificator **liniar** (demonstrabil)
- (−) Ipoteza de independență e rar adevărată
- (−) Discretizarea pierde informație

---

## Lab 8 — SVM și Bag-of-Words

**Fișiere:** `Laborator8_Teorie.ipynb`, `Laborator8.ipynb`, `svc.ipynb`, `tutorial_data_preprocessing_svm.ipynb`

### Bag-of-Words (BoW)

**Reprezentare text** ca vector de frecvențe — **pierde ordinea** cuvintelor.

Pași:
1. Tokenizare (split pe spații, eliminare punctuație)
2. Construire dicționar $D$ din cele mai frecvente $N$ cuvinte (ex. 1000)
3. Vector frecvențe: $v_k$ = de câte ori apare cuvântul $k$ în text
4. **Normalizare** (important pentru texte de lungimi diferite):
   - $L_1$: $v / \|v\|_1$ (suma = 1)
   - $L_2$: $v / \|v\|_2$ (norma euclidiană = 1)

### SVM — Support Vector Machine

**Idee:** găsește hiperplanul de **margine maximă** între clase.

**Clasificare:** $f(x) = \text{sign}(w^T x + b)$

**Funcție de pierdere (hinge loss) + regularizare:**
$$\min_{w,b} \frac{1}{2}\|w\|^2 + C \sum_i \max(0, 1 - y_i f(x_i))$$

- **$C$ mare** → margine mică, acuratețe mare pe train (risc overfitting)
- **$C$ mic** → margine mare, toleră erori pe train

### Kernel trick
Mapare implicită în spațiu de dimensiune mai mare:
| Kernel | Tip suprafață |
|--------|---------------|
| `linear` | hiperplan |
| `poly` | polinomial |
| `rbf` | neliniar, foarte flexibil |

### Multi-class SVM (sklearn)
- **One-vs-All (OvA):** $n$ clasificatori, fiecare separă o clasă de restul
- **One-vs-One (OvO):** $n(n-1)/2$ clasificatori, vot majoritar (default sklearn)

### Pipeline lab (spam detection)
1. Preprocesare text → tokens
2. BoW (top 1000 cuvinte din **doar train**)
3. Normalizare L2
4. `svm.LinearSVC(C=...)` — tune $C$ pe validation
5. Evaluare pe test

**Observație:** normalizarea L2 crește acuratețea și elimină convergence warnings.

### Split date
- ~68% train, ~12% validation, ~20% test
- **Nu include niciodată** cuvinte din test în dicționarul BoW

---

## Lab 9 — Regresia Liniară

**Fișiere:** `1. Introduction.ipynb`, `2. Linear Regression _ implementation.ipynb`, `0_linear_regression_from_scratch.ipynb`

### Model
$$y = a_0 + a_1 x_1 + a_2 x_2 + \cdots + \epsilon, \quad \epsilon \sim \mathcal{N}(0, \sigma^2)$$

### Funcția de cost — MSE / SSE
$$\text{SSE} = \sum_i (y_i - \hat{y}_i)^2, \qquad \text{MSE} = \frac{1}{n}\sum_i (y_i - \hat{y}_i)^2$$

Maximizarea likelihood-ului gaussian ⇔ minimizarea MSE.

### Soluție analitică (OLS)
$$\hat{w} = (X^T X)^{-1} X^T y$$

### sklearn
```python
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X, y)
model.coef_      # panta / coeficienți (cu underscore!)
model.intercept_ # bias
model.predict(X_new)
```

### Regresie multiplă
$$y = a_0 + a_1 x_1 + a_2 x_2 + a_3 x_3 + \cdots$$
Fiecare feature are un coeficient; modelul e tot **liniar** în parametri.

### Regresie polinomială (= tot linear regression!)
Adaugi features noi: $x, x^2, x^3, \ldots$ — modelul rămâne liniar în coeficienți $a_i$.

```python
from sklearn.preprocessing import PolynomialFeatures
poly = PolynomialFeatures(degree=3)
X_poly = poly.fit_transform(X)
```

### Regularizare (din notebook avansat)

| Model | Penalizare | Efect |
|-------|------------|-------|
| **Ridge (L2)** | $\lambda \sum w_i^2$ | coeficienți mici, toți nenuli |
| **Lasso (L1)** | $\lambda \sum |w_i|$ | coeficienți exact 0 → feature selection |

### Train / validation / test
- Validezi pe date nevăzute în timpul antrenării
- Test set-ul se folosește **o singură dată** la final

---

## Lab 10 — Perceptron și MLP

**Fișiere:** `1_Multilayer_Perceptron.ipynb`, `[Tutorial]_Perceptron_Algorithm.ipynb`

### Perceptron (clasificator liniar istoric)
- Input → sumă ponderată → funcție de activare → output
- Regula de update când clasifică greșit
- Convergență garantată doar dacă datele sunt **liniar separabile**

### MLP (Multilayer Perceptron) — rețea feedforward

**Arhitectură lab (MNIST):**
```
Input 1×28×28 → Flatten(784) → Linear(784→250) → ReLU
              → Linear(250→100) → ReLU → Linear(100→10) → output
```

**Parametri:** $784 \cdot 250 + 250 + 250 \cdot 100 + 100 + 100 \cdot 10 + 10 = 222{,}360$

### Componente cheie

| Componentă | Rol |
|------------|-----|
| **Linear (Fully Connected)** | $y = Wx + b$ — fiecare neuron conectat la toți din stratul anterior |
| **ReLU** | $\max(0, x)$ — activare non-liniară |
| **Flatten** | tensor imagine → vector 1D |
| **Dropout** | maschează neuroni aleator (doar la train) → reduce overfitting |
| **BatchNorm** | normalizează activările per batch (train) sau global (eval) |

### De ce straturi ascunse?
- Straturile aproape de input învață features **generale** (muchii, curbe)
- Straturile ulterioare combină features în reprezentări **de nivel înalt**
- Compresia (mai puțini neuroni) forțează rețeaua să învețe reprezentări utile

### Loss: CrossEntropyLoss
Combină **softmax** + **negative log-likelihood**:

$$\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}}$$

$$\text{NLL}(\hat{y}, y) = -\log(\text{softmax}(\hat{y})[y])$$

Intuiție: pierdere mică când probabilitatea clasei corecte e mare.

### Normalizare date
- Scade mean, împarte la std (calculat **doar pe train**)
- Ajută la convergență și evită minime locale

### Data augmentation (train only)
- `RandomRotation`, `RandomCrop`, `RandomHorizontalFlip`
- Validation/test: **fără** augmentare (date consistente)

### Split corect
- Train / Validation / Test
- Validation creat din **train**, niciodată din test
- `random_split` pe train; validation cu transforms de test (`deepcopy`)

### Optimizator
- **Adam** — default bun pentru majoritatea cazurilor
- **SGD + momentum** — alternativă clasică

---

## Lab 11 — Deep Learning (PyTorch)

**Fișiere:** `1_1_Neural_network_basics.ipynb`, `1_2_PyTorch_for_computer_vision.ipynb`, `2_1_Building_a_CNN.ipynb`, `2_2_Transfer_learning.ipynb`, `3_1_Optimisation_and_training.ipynb`, `Pytorch_Tutorial.ipynb`

### Pipeline PyTorch (de știut complet)

```
Tensor → Dataset → DataLoader (batches) → Model(nn.Module)
→ Loss → Optimizer → Training Loop → Eval
```

### nn.Module
```python
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(784, 10)
    def forward(self, x):
        return self.fc(x)
```

### Training loop
```python
model.train()
for inputs, labels in train_loader:
    optimizer.zero_grad()
    outputs = model(inputs)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()
```

### Evaluare
```python
model.eval()
with torch.no_grad():
    outputs = model(inputs)
```

### Tensori PyTorch
- `shape`, `dtype`, `device`
- `.to(device)` pentru GPU
- `.numpy()` doar pe CPU (nu direct de pe GPU)
- `unsqueeze(dim)` — adaugă dimensiune batch

### Transforms (vision)
- `ToTensor()` — PIL → tensor, scale [0,1]
- `Normalize(mean, std)` — standardizare per canal
- `RandomHorizontalFlip`, `RandomRotation` — augmentare

### CNN (Conv2D) — arhitectură tipică

```
Input (C×H×W) → Conv2d → ReLU → MaxPool2d → Conv2d → ReLU → MaxPool2d
→ Flatten → Linear → ReLU → Linear → output (nr. clase)
```

**Conv2d:** filtru 2D care alunecă pe imagine, învață pattern-uri locale (muchii, texturi).

**MaxPool2d:** reduce dimensiunea spațială (downsampling), păstrează feature-ul dominant.

**Formule dimensiune (2D):**
$$H_{out} = \left\lfloor \frac{H_{in} + 2p - k}{s} \right\rfloor + 1$$

**Parametri Conv2d:** $\text{params} = C_{out} \times (C_{in} \times k \times k + 1)$

### Transfer Learning

Când ai **puține date** (ex. 244 imagini):
1. Încarci model **pre-antrenat** (ResNet18/50 pe ImageNet)
2. Două strategii:
   - **Fine-tuning:** antrenezi toți parametrii pe datele noi
   - **Feature extraction:** **îngheți** (freeze) straturile conv, antrenezi doar ultimul strat Linear

```python
for param in model.parameters():
    param.requires_grad = False  # freeze
model.fc = nn.Linear(512, num_classes)  # înlocuiești ultimul strat
```

### Optimizare avansată (Lab 3.1)

| Tehnică | Idee |
|---------|------|
| **Early stopping** | Oprești când validation loss nu scade timp de `patience` epoci |
| **Learning rate scheduler** | `scheduler.step()` — reduce LR în timp |
| **Hyperparameter tuning** | Grid search / k-fold CV pe validation |
| **k-fold CV** | Antrenezi pe $k-1$ fold-uri, validezi pe 1; repeți $k$ ori |

**Regulă:** hyperparametrii se optimizează **în tandem** (nu unul câte unul).

**După CV:** reantrenezi pe **întregul** train set cu cei mai buni hyperparametri.

### Overfitting vs underfitting
- Train loss ↓, val loss ↑ → **overfitting**
- Ambele loss-uri mari → **underfitting**
- Train loss < val loss la început e normal (val se calculează după update)

### GPU
```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
inputs = inputs.to(device)
```

---

## Lab 11 — Text Embeddings

**Fișiere:** `TF_IDF.ipynb`, `intro_word_embeddings.ipynb`, `spacy_notebook.ipynb`, `trasnformer_notebook.ipynb`, `baseline.ipynb`

### TF-IDF (Term Frequency – Inverse Document Frequency)

Măsoară importanța unui cuvânt într-un document relativ la un corpus:
$$\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \text{IDF}(t)$$
$$\text{IDF}(t) = \log \frac{N}{|\{d : t \in d\}|}$$

- Cuvinte frecvente în toate documentele → IDF mic → importanță mică
- Cuvinte rare dar relevante → IDF mare → importanță mare
- sklearn: `TfidfVectorizer`

### Reprezentări text — evoluție

| Metodă | Idee | Ordine cuvinte? |
|--------|------|-----------------|
| **One-hot** | vector sparse, 1 la indexul cuvântului | nu |
| **BoW** | frecvențe în dicționar | nu |
| **TF-IDF** | frecvențe ponderate | nu |
| **Word2Vec/GloVe** | vector dens antrenat, cuvinte similare aproape | nu (per cuvânt) |
| **Word embeddings contextuale** (BERT, RoBERTa) | vector diferit per context | da (contextual) |
| **Transformers** | self-attention, reprezentări secvențiale | da |

### Word Embeddings
- Fiecare cuvânt → vector dens de dimensiune $n$ (ex. 300)
- Antrenate astfel încât cuvinte similare sunt aproape în spațiul embedding
- Două abordări:
  1. **Învățate end-to-end** cu task-ul principal (sentiment, clasificare)
  2. **Pre-antrenate** (Word2Vec, GloVe, FastText) — transfer

### CNN pe text (din intro_word_embeddings)
- `SeparableConv1D` pe secvențe de embeddings
- Analogie: Conv1D pe text ≈ Conv2D pe imagini, dar pe axa temporală
- Util pentru clasificare sentiment pe IMDB

### Transformers / BERT
- **Tokenizare subword** (nu 1 token = 1 cuvânt)
- Modele pre-antrenate: `xlm-roberta-base`, BERT, RoBERTa
- HuggingFace: `AutoTokenizer`, `AutoModel`
- Vizualizare attention: BertViz

---

## Lab 12 — Segmentare Semantică

**Fișiere:** `Lab_12.ipynb` (U-Net, ResNet, Kvasir-SEG dataset)

### Task: Semantic Segmentation
- Input: imagine
- Output: **mască** per pixel (fiecare pixel etichetat)
- Diferit de clasificare (o etichetă per imagine) și de detectare (bounding boxes)

### Arhitecturi
- **U-Net:** encoder-decoder cu skip connections
- **ResNet** ca backbone (feature extractor pre-antrenat)
- **DeepLab** (menționat în Lab 11 exercises)

### Loss functions segmentare

| Loss | Formulă / idee |
|------|----------------|
| **Dice Loss** | $1 - \frac{2|X \cap Y| + \epsilon}{|X| + |Y| + \epsilon}$ — overlap |
| **BCE + Dice** | combină binary cross-entropy cu Dice |

### Metrici segmentare
- **Precision, Recall, F1** pe pixeli
- **IoU / Jaccard:** $\frac{|X \cap Y|}{|X \cup Y|}$
- **Dice score:** $\frac{2|X \cap Y|}{|X| + |Y|}$

### Training loop (identic cu PyTorch standard)
```python
def train(model, loader, optimizer, loss_fn, device):
    model.train()
    for x, y in loader:
        optimizer.zero_grad()
        y_pred = model(x)
        loss = loss_fn(y_pred, y)
        loss.backward()
        optimizer.step()

def evaluate(model, loader, loss_fn, device):
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            y_pred = model(x)
            loss = loss_fn(y_pred, y)
```

---

## Lab 13 — Object Detection (YOLO)

**Fișiere:** `train_yolov8_object_detection_on_custom_dataset.ipynb`, `object_tracking.ipynb`, `yolo_kvasir_solution.ipynb`

### Object Detection vs Clasificare vs Segmentare

| Task | Output |
|------|--------|
| **Clasificare** | o etichetă per imagine |
| **Detectare** | bounding boxes + clase |
| **Segmentare semantică** | mască per pixel, per clasă |
| **Instance segmentation** | mască per pixel, per **instanță** |

### YOLO (You Only Look Once)
- Detectare în **o singură trecere** forward (rapid, real-time)
- Versiuni: YOLOv8, YOLO11, YOLO26 (Ultralytics)
- Antrenare pe dataset custom (format Roboflow / YOLO format)
- CLI: `yolo task=detect mode=train model=yolov8n.yaml`
- Moduri: `train`, `val`, `predict`, `export`

### Pipeline YOLO custom
1. Pregătire dataset (imagini + annotations bounding box)
2. `yolo task=detect mode=train model=yolov8n.pt data=custom.yaml`
3. Validare: `mode=val`
4. Inferență: `mode=predict`

### Object Tracking
- Extinde detectarea: urmărește obiecte între cadre video
- Instance segmentation + tracking (culori diferite per track)

---

## Tabel comparativ algoritmi

### Supervizat vs Nesupervizat

| | Supervizat | Nesupervizat |
|---|-----------|--------------|
| **Are etichete?** | Da | Nu |
| **Exemple** | K-NN, NB, SVM, LR, MLP, CNN | K-Means, DBSCAN |
| **Scop** | predicție | descoperire structură |

### Clasificatori din labs

| Algoritm | Tip | Liniar? | Probabilistic? | Lazy? |
|----------|-----|---------|----------------|-------|
| K-NN | discriminativ | nu (neliniar) | nu | **da** |
| Naive Bayes | **generativ** | **da** | **da** | nu |
| SVM | discriminativ | da (kernel linear) | nu | nu |
| Logistic Reg | discriminativ | da | da | nu |
| Perceptron/MLP | discriminativ | da (perceptron) / nu (MLP) | nu | nu |
| CNN | discriminativ | nu | nu | nu |

### Când folosești ce?

| Situație | Algoritm recomandat |
|----------|---------------------|
| Date puține, features independente | Naive Bayes |
| Text, spam | BoW + SVM |
| Imagini mari, multe date | CNN |
| Imagini, date puține | Transfer Learning |
| Clustere sferice, știi K | K-Means |
| Clustere formă arbitrară, outliers | DBSCAN |
| Baseline simplu, interpretabil | K-NN sau LR |
| Regresie, relație liniară | Linear Regression |
| Detectare obiecte | YOLO |
| Segmentare imagini medicale | U-Net |

---

## Checklist: ce trebuie să știi

### Fundamente
- [ ] Accuracy, precision, recall, F1, MSE, MAE, confusion matrix
- [ ] Train / validation / test split — de ce și cum
- [ ] Overfitting vs underfitting — cum recunoști
- [ ] Normalizare/standardizare — de ce contează

### NumPy & vizualizare
- [ ] Shape, slicing, broadcasting, operații pe axe
- [ ] `plt.plot`, `plt.scatter`, `plt.imshow`
- [ ] Normalizare: `(x - mean) / std`

### Algoritmi clasici
- [ ] **K-Means:** algoritm, WCSS, elbow, silhouette, limitări
- [ ] **DBSCAN:** eps, min_samples, core/border/noise, vs K-Means
- [ ] **K-NN:** algoritm lazy, L1/L2, alegere k, limitări
- [ ] **Naive Bayes:** Bayes, ipoteza naivă, log-prob, variante (Gaussian/Multinomial/Bernoulli)
- [ ] **SVM:** margine maximă, C, kernel, OvO/OvA
- [ ] **BoW:** tokenizare, frecvențe, normalizare L1/L2
- [ ] **Regresie liniară:** MSE, OLS, polinomial, ridge/lasso

### Deep Learning
- [ ] **Perceptron/MLP:** straturi, ReLU, forward pass, nr. parametri
- [ ] **Softmax + CrossEntropyLoss** — de ce împreună
- [ ] **CNN:** Conv, Pool, Flatten, dimensiuni output, parametri
- [ ] **Conv1D:** analog pe secvențe (vezi `Ghid_Examen_ML.md` secțiunea 16)
- [ ] **PyTorch pipeline:** train/eval, zero_grad, backward, step, no_grad
- [ ] **Transfer learning:** fine-tuning vs feature extraction, freeze
- [ ] **Early stopping, hyperparameter tuning, k-fold CV**
- [ ] **Data augmentation** — doar pe train
- [ ] **Dropout, BatchNorm** — comportament train vs eval

### NLP & Text
- [ ] BoW, TF-IDF, diferența față de word embeddings
- [ ] One-hot vs embedding dens
- [ ] Word embeddings: antrenate vs pre-antrenate
- [ ] Transformers: tokenizare subword, modele pre-antrenate

### Computer Vision avansat
- [ ] Clasificare vs detectare vs segmentare
- [ ] YOLO: detectare one-stage
- [ ] U-Net: segmentare semantică, Dice loss
- [ ] Metrici segmentare: IoU, Dice, precision/recall pe pixeli

### Formule esențiale (labs)

| Concept | Formulă |
|---------|---------|
| WCSS | $\sum_k \sum_{x \in C_k} \|x - \mu_k\|^2$ |
| MSE | $\frac{1}{n}\sum(y_i - \hat{y}_i)^2$ |
| OLS | $\hat{w} = (X^TX)^{-1}X^Ty$ |
| Bayes (NB) | $P(y|X) \propto P(y) \prod_j P(x_j|y)$ |
| Log-score NB | $\arg\max_i [\log P(c=i) + \sum_j \log P(x_j|c=i)]$ |
| Hinge loss | $\max(0, 1 - y_i f(x_i))$ |
| Softmax | $e^{x_i} / \sum_j e^{x_j}$ |
| Dice | $2|X \cap Y| / (|X| + |Y|)$ |
| Conv1D/2D out | $\lfloor(L_{in}+2p-k)/s\rfloor + 1$ |
| Conv params | $C_{out}(C_{in} \cdot k^{dim} + 1)$ |

---

## Fișiere sursă per laborator

| Lab | Notebook-uri principale (teorie) |
|-----|-------------------------------|
| 1 | `Laborator 1.ipynb` |
| 2 | `Laborator 2.ipynb`, `Numpy_Linear_Algebra_EDA_tutorial.ipynb` |
| 3 | `0_kmeans_tutorial_exercises.ipynb`, `6_practical-k-means-syntethic.ipynb` |
| 4 | `tutorial_dbscan.ipynb`, `dbscan-vs-k-means-visualizing-the-difference.ipynb` |
| 5 | `Laborator5_KNN_MNIST_Complet.ipynb`, `tutorial_knn.ipynb` |
| 6 | `Laborator_6_Teorie_Naive_Bayes.ipynb`, `tutorial_naive_bayes.ipynb` |
| 8 | `Laborator8_Teorie.ipynb`, `svc.ipynb` |
| 9 | `1. Introduction.ipynb`, `2. Linear Regression _ implementation.ipynb` |
| 10 | `1_Multilayer_Perceptron.ipynb` |
| 11 | `1_1`–`3_1`, `Pytorch_Tutorial.ipynb`, `2_2_Transfer_learning.ipynb` |
| 11+ | `TF_IDF.ipynb`, `intro_word_embeddings.ipynb`, `trasnformer_notebook.ipynb` |
| 12 | `Lab_12.ipynb` |
| 13 | `train_yolov8_object_detection_on_custom_dataset.ipynb` |

---

*Pentru teoria de examen (MLE, MAP, LogReg derivări, etc.) vezi `Ghid_Examen_ML.md`.*
