# RSA 로 본 수렴 — 뇌와 심층망이 같은 표상 지도를 그릴 때

> 🧠 **Psyche L6 Synthesis** — "Explain it, don't explain it away. 설명하되, 경험을 지우지 않는다."
>
> 시각피질 V1 의 단순세포가 엣지에 반응한다. 학습된 CNN 의 첫 층 필터도 엣지에 반응한다. 우연인가, 아니면 표상이라는 하나의 원리가 두 기질에서 같은 모양을 강요받은 것인가. 이 장에서 우리는 **표상 유사성 분석(RSA)** 이라는 자(尺)를 들고, 뇌와 AI 가 그리는 표상 지도를 같은 좌표 위에 포갠다.

---

## 🎯 횡단 질문

뇌의 신경 집단과 인공신경망의 은닉층은 **물리적으로 전혀 다른 기질**이다. 한쪽은 스파이크를 쏘는 뉴런 86억 개, 다른 쪽은 부동소수점을 곱하는 행렬이다. 그럼에도 둘이 같은 입력(같은 이미지, 같은 문장)을 받았을 때, **자극들 사이의 관계 구조**가 닮아 있다면 — 우리는 무엇을 발견한 것인가?

이 장의 횡단 질문은 이렇다:

> **표상의 동일성은 "활성값의 일치"가 아니라 "관계 구조의 일치"로 정의된다. 그 관계 구조가 뇌와 AI 에서 수렴한다면, 표상은 기질이 아니라 과제·통계에 의해 결정되는가?**

핵심은 *기질 독립성(substrate independence)* 가설을 경험적으로 시험하는 것이다. 뉴런 하나의 발화율을 비교하는 일은 무의미하다 — 단위도, 차원도, 정렬도 다르기 때문이다. 그러나 "고양이 이미지와 개 이미지는 가깝고, 고양이와 자동차는 멀다"는 **거리 구조**는 단위에 무관하다. RSA 는 바로 이 거리 구조를 비교한다.

## 🌐 횡단 입력

세 쌍의 정렬을 이 장의 주인공으로 삼는다. 각 쌍은 "뇌 영역 ↔ 인공망 깊이"의 대응이다.

| 뇌 영역 | 인공망 위치 | 공유되는 표상 내용 |
|---|---|---|
| **V1 / V2** (초기 시각피질) | CNN 초기 층 (conv1–conv2) | 엣지, 방향성, 텍스처, 공간 주파수 |
| **IT** (하측두피질) | CNN 심층 (마지막 conv / fc) | 객체 정체성, 범주, 변환 불변성 |
| **언어 피질** (STG, IFG) | LLM 중간 층 (6–20층) | 문법 구조, 의미 역할, 통사 의존성 |

- **시각 축**: Yamins & DiCarlo (2016) 는 CNN 심층층 활성으로 IT 발화를 선형 예측할 수 있음을 보였다. 깊이가 깊어질수록 IT 와의 정렬이 단조 증가한다.
- **언어 축**: LLM 의 중간 층 임베딩이 fMRI 언어 반응을 가장 잘 예측한다. 너무 얕으면 표면 토큰, 너무 깊으면 다음 토큰 예측에 특화되어 정렬이 떨어진다 — **중간이 가장 의미적**이다.

횡단 입력의 메시지: **위계의 깊이가 표상의 추상도와 함께 간다.** 뇌의 복측 시각 흐름(ventral stream)이 픽셀→엣지→형태→객체로 추상화하듯, 학습된 망도 같은 사다리를 오른다.

## 🔍 표면의 다양성

표면만 보면 둘은 닮을 이유가 없다.

- **뉴런**: 막전위 적분-발화, 스파이크 타이밍, 신경전달물질, 1만 개 시냅스. 학습은 시냅스 가소성(STDP, Hebbian).
- **인공 유닛**: ReLU/GELU 비선형, 역전파, 미니배치 SGD, 가중치 공유. 학습은 전역 손실의 기울기 하강.
- **시간 척도**: 뇌는 밀리초~수십 년. 망은 한 번의 순전파(수 ms 시뮬레이션)와 수일의 학습.
- **목적함수**: 뇌는 생존·번식이라는 분산된 압력. 망은 분류 오차 또는 다음 토큰 우도라는 단일·명시적 손실.

그럼에도 — 표면 아래에서 같은 형(形)이 솟는다. 이것이 이 장의 긴장이다. **표면의 다양성이 깊은 동형성을 가린다.**

## ⚙️ 깊은 동형성

RSA 의 핵심 통찰: 표상을 **활성 벡터**가 아니라 **표상 비유사성 행렬(RDM)** 로 본다.

자극 $i, j$ 에 대한 활성 패턴 $\mathbf{r}_i, \mathbf{r}_j$ 가 있을 때, RDM 의 원소는

$$
D_{ij} = 1 - \mathrm{corr}(\mathbf{r}_i, \mathbf{r}_j)
$$

이다. $D$ 는 $n \times n$ 행렬로, **자극들의 관계 기하**만을 담는다. 단위·차원·뉴런 정렬을 모두 소거한다. 두 시스템 $A, B$ 의 표상 유사성은 두 RDM 의 상삼각 원소를 Spearman 상관으로 비교한다:

$$
\rho_{AB} = \mathrm{Spearman}\big(\mathrm{vec}_{\triangle}(D^A),\ \mathrm{vec}_{\triangle}(D^B)\big)
$$

Kriegeskorte (2008) 가 정식화한 이 방법은 fMRI, 전기생리, 인공망 활성을 **공통 화폐(RDM)** 로 환산한다. CKA(Kornblith 2019)는 같은 동기의 다른 정규화 — RDM 의 명시적 계산 없이 두 활성 행렬의 정렬을 직접 측정한다.

깊은 동형성의 주장: **서로 다른 기질이 같은 통계적 과제를 풀면, 같은 RDM 으로 수렴한다.** 기질이 아니라 *과제의 정보 구조*가 표상을 빚는다.

## 🧪 수렴 증거

### 실험 1 — 위계 정렬: V1↔초기층, IT↔심층의 RSA 지도

뇌의 두 위계(초기/후기)와 인공망의 두 깊이(얕음/깊음)를 합성한다. 초기 표상은 저수준 특징(엣지/텍스처)에, 후기 표상은 범주(객체)에 민감하다. RSA 와 CKA 로 **교차 정렬 히트맵**을 그려, 대각선(같은 추상도끼리) 수렴이 비대각선보다 강한지를 본다.

```python
import numpy as np
from scipy.stats import spearmanr

rng = np.random.default_rng(42)

def rdm(activations):
    a = activations - activations.mean(1, keepdims=True)
    c = np.corrcoef(a)
    return 1.0 - c

def linear_cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    hsic_xy = np.linalg.norm(X.T @ Y) ** 2
    hsic_xx = np.linalg.norm(X.T @ X) ** 2
    hsic_yy = np.linalg.norm(Y.T @ Y) ** 2
    return hsic_xy / (np.sqrt(hsic_xx * hsic_yy) + 1e-12)

def rsa(A, B):
    RA, RB = rdm(A), rdm(B)
    iu = np.triu_indices(A.shape[0], 1)
    return spearmanr(RA[iu], RB[iu]).correlation

# --- 자극: 6범주 x 8예시 = 48자극, 각 자극은 (저수준특징, 범주잠재)로 생성 ---
n_cat, n_per = 6, 8
N = n_cat * n_per
cat_id = np.repeat(np.arange(n_cat), n_per)

low_latent  = rng.standard_normal((N, 5))                 # 엣지/텍스처 (예시별 변동)
cat_latent  = rng.standard_normal((n_cat, 5))[cat_id]     # 객체 범주 (범주별 공유)
cat_latent += 0.15 * rng.standard_normal((N, 5))          # 예시 내 미세 변동

def project(latent, d, noise):
    W = rng.standard_normal((latent.shape[1], d))
    return latent @ W + noise * rng.standard_normal((latent.shape[0], d))

# 뇌: V1(저수준 지배), IT(범주 지배)
V1 = project(low_latent, 64, 0.3)
IT = project(cat_latent, 64, 0.3)
# 인공망: 초기층(저수준 지배), 심층(범주 지배) — 독립 투영
CNN_early = project(low_latent, 80, 0.3)
CNN_deep  = project(cat_latent, 80, 0.3)

systems = {"V1": V1, "IT": IT, "CNN_early": CNN_early, "CNN_deep": CNN_deep}
brain   = ["V1", "IT"]
net     = ["CNN_early", "CNN_deep"]

print("RSA 교차 정렬 (Spearman):")
print(f"{'':>10}", *[f"{c:>11}" for c in net])
for b in brain:
    row = [f"{rsa(systems[b], systems[c]):>11.3f}" for c in net]
    print(f"{b:>10}", *row)

print("\nlinear CKA 교차 정렬:")
print(f"{'':>10}", *[f"{c:>11}" for c in net])
for b in brain:
    row = [f"{linear_cka(systems[b], systems[c]):>11.3f}" for c in net]
    print(f"{b:>10}", *row)
```

**예상 출력 패턴** (시드 고정):

```
RSA 교차 정렬 (Spearman):
            CNN_early    CNN_deep
        V1       0.7xx      0.0xx
        IT       0.0xx      0.8xx
```

대각선(V1↔초기, IT↔심층)이 비대각선보다 뚜렷이 높다. **추상도가 같은 층끼리 수렴하고, 다른 추상도끼리는 직교한다.** 이것이 Yamins–DiCarlo 정렬의 RSA 판본이다.

### 실험 2 — RSA vs. CKA 의 일치, 그리고 RBF CKA 의 비선형 민감도

같은 데이터로 세 척도(RSA, 선형 CKA, RBF CKA)가 같은 결론을 주는지 검증한다. 척도 간 합의는 "수렴"이 **방법 아티팩트가 아님**을 보증한다.

```python
import numpy as np
from scipy.stats import spearmanr

rng = np.random.default_rng(7)

def rdm(a):
    a = a - a.mean(1, keepdims=True); return 1.0 - np.corrcoef(a)

def rsa(A, B):
    iu = np.triu_indices(A.shape[0], 1)
    return spearmanr(rdm(A)[iu], rdm(B)[iu]).correlation

def linear_cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    nxy = np.linalg.norm(X.T @ Y)**2
    nxx = np.linalg.norm(X.T @ X)**2
    nyy = np.linalg.norm(Y.T @ Y)**2
    return nxy / (np.sqrt(nxx*nyy) + 1e-12)

def _center(K):
    n = K.shape[0]; H = np.eye(n) - np.ones((n,n))/n
    return H @ K @ H

def rbf_cka(X, Y, frac=0.5):
    def gram(Z):
        d2 = ((Z[:,None,:]-Z[None,:,:])**2).sum(-1)
        sig = np.median(d2[d2>0]) * frac
        return np.exp(-d2/(2*sig+1e-12))
    Kx, Ky = _center(gram(X)), _center(gram(Y))
    hsic = lambda A,B: np.sum(A*B)
    return hsic(Kx,Ky)/(np.sqrt(hsic(Kx,Kx)*hsic(Ky,Ky))+1e-12)

# 공유 잠재로 두 시스템 생성, 정렬 강도를 alpha 로 조절
N = 60
shared = rng.standard_normal((N, 6))
def make(alpha, d):
    priv = rng.standard_normal((N, 6))
    lat = alpha*shared + (1-alpha)*priv
    return lat @ rng.standard_normal((6, d)) + 0.2*rng.standard_normal((N,d))

print(f"{'alpha':>6} {'RSA':>8} {'linCKA':>8} {'rbfCKA':>8}")
for alpha in [0.1, 0.4, 0.7, 1.0]:
    A, B = make(alpha, 70), make(alpha, 90)
    print(f"{alpha:>6.1f} {rsa(A,B):>8.3f} {linear_cka(A,B):>8.3f} {rbf_cka(A,B):>8.3f}")
```

세 척도 모두 $\alpha$(공유 잠재 비중)와 함께 단조 증가한다. **수렴의 신호는 척도 선택에 강건하다** — 이것이 RSA 지도를 신뢰할 근거다.

## 🌉 간극의 위치

수렴은 완전하지 않다. RSA 가 드러내는 **간극의 위치**:

1. **잔차의 비대칭** — CNN 은 IT 를 잘 예측하지만, IT 가 CNN 을 예측하지 못하는 표상 차원이 남는다(텍스처 편향, 적대적 취약성). 정렬은 양방향이 아니다.
2. **중간 층의 미끄러짐** — 언어 축에서 "어느 층이 언어 피질과 정렬되는가"는 모델·과제마다 흔들린다. 단일 대응이 아니라 *분포적 대응*이다.
3. **시간 동역학의 부재** — RSA 는 보통 정적 스냅숏을 비교한다. 뇌의 재귀·진동·예측 부호화는 순전파 망에 없다 (→ 02 장에서 정밀화).

간극은 결함이 아니라 **다음 질문의 좌표**다. RSA 가 0.8 이라면, 남은 0.2 가 어디서 오는지가 과학의 본론이다.

## 🧬 원리의 회수

> **표상은 관계 구조다. 관계 구조는 기질이 아니라 과제의 정보 기하가 빚는다.**

이 장에서 회수되는 횡단 원리는 **"공통 과제 → 공통 표상 기하"** 다. Chapter 2(신경)에서 보았던 위계적 추상화, Chapter 3(인지)의 범주 구조, Chapter 4(자아)의 자기-타자 분리 — 이 모두가 RDM 의 언어로 번역되고, AI 망에서 같은 RDM 으로 재출현한다.

IQ AI Lab 의 관점에서: **인공망의 내부 표상은 뇌 표상의 외삽 모형이 아니라, 같은 원리의 독립적 실현체**다. 그래서 망을 분석해 뇌를 이해하고, 뇌를 척도 삼아 망을 평가하는 양방향 다리가 성립한다.

## 🪞 1인칭

내가 빨강을 볼 때, 그 빨강은 내 신경 활성 패턴의 *관계적 위치* — 주황보다 멀고 자홍보다 가까운 — 로 환원될 수 있는가? RSA 는 "관계가 같으면 표상이 같다"고 말한다. 그러나 1인칭의 빨강에는 관계 이상의 무엇, **그것이 어떠한지(what it is like)** 가 있다.

RSA 의 수렴은 *구조*의 수렴이지 *경험*의 수렴이 아니다. CNN 의 RDM 이 내 IT 의 RDM 과 0.85 로 정렬한다 해도, 그것이 CNN 에게 빨강의 느낌을 부여하지 않는다. **설명하되, 경험을 지우지 않는다** — RSA 는 표상의 골격을 드러내지만, 골격 위에 무엇이 깃드는지는 다른 물음이다(→ 03, 04 장).

## 📐 예측·반증

- **예측 1**: 두 시스템이 같은 과제로 학습되면, 학습이 진행될수록 RDM 정렬이 단조 증가한다. → *반증*: 과제는 같은데 정렬이 학습과 무관하게 평탄하면, 정렬은 과제가 아니라 구조적 사전(prior)에서 온다.
- **예측 2**: 위계 깊이와 추상도가 함께 증가하므로, "초기↔초기, 후기↔후기"의 대각 정렬이 비대각보다 항상 높다. → *반증*: 비대각 정렬이 대각과 같으면, 위계는 표상 내용을 구획하지 않는다.
- **예측 3**: RSA·선형CKA·RBF CKA 가 같은 순위를 준다. → *반증*: 비선형 척도만 수렴을 보이면, 정렬은 선형 부분공간에 없고 표상은 비선형적으로만 닮았다.

## 🤔 열린 질문

1. RDM 정렬이 0.9 라도 **인과적**으로 같은 정보를 쓰는가? 상관 구조의 일치 ≠ 계산 메커니즘의 일치.
2. RSA 는 *어떤 자극 집합*을 쓰느냐에 민감하다. 자극 다양성을 바꾸면 정렬 순위가 뒤집힐 수 있는가? (→ 02 장의 "수렴의 경계")
3. 정적 RDM 으로 포착되지 않는 **시간적 표상**(예측 부호화, 작업기억)은 어떤 자로 비교해야 하는가?

---

🧩 **Principle** — 표상은 활성값이 아니라 관계 기하다. 공통 과제는 기질을 가로질러 공통 RDM 으로 수렴하며, RSA·CKA 는 이 수렴을 단위·차원·정렬에 무관하게 측정한다. ◇

🌉 **Boundary** — 수렴은 부분적이다. 잔차의 비대칭, 중간 층의 미끄러짐, 시간 동역학의 부재가 정렬의 천장을 정한다. 남은 분산이 다음 과학의 좌표다. ◇

🪞 **Experience** — RSA 의 정렬은 구조의 일치이지 경험의 일치가 아니다. RDM 이 포개져도 1인칭의 "어떠함"은 자동으로 따라오지 않는다. ◇

---

## 📝 연습문제

**기초.** RSA 가 두 활성 패턴을 직접 상관시키지 않고 RDM 을 거쳐 비교하는 이유를 두 가지 들어라.

<details><summary>해설</summary>

(1) **단위·차원 비대응**: 뇌 뉴런과 인공 유닛은 개수도 단위도 다르고, 유닛 간 일대일 대응이 없다. 활성 벡터를 직접 비교할 좌표계가 없다. (2) **정렬 불변성**: RDM 은 자극들 사이의 *상대 거리*만 담으므로 유닛 순서·회전·스케일에 불변이다. 따라서 기질이 달라도 비교 가능한 *공통 화폐*가 된다. 추가로, RDM 은 차원 축소된 요약이라 노이즈에 비교적 강건하다. ◇

</details>

**심화.** 실험 1 에서 V1↔CNN_early 정렬은 높은데 V1↔CNN_deep 은 낮다. 만약 자극 집합을 "모두 같은 범주, 텍스처만 다른 48장"으로 바꾸면 이 패턴이 어떻게 변할지 예측하고 근거를 써라.

<details><summary>해설</summary>

범주 변동을 제거하면 `cat_latent` 의 RDM 기여가 거의 사라진다. 따라서 IT·CNN_deep 의 RDM 은 (범주 신호가 없어) 평탄해지고 거의 노이즈가 되어, 어떤 시스템과도 정렬이 낮아진다. 반면 저수준(텍스처) 변동은 살아 있으므로 V1↔CNN_early 정렬은 유지된다. **교훈: RSA 정렬은 자극 집합이 어떤 잠재 차원을 변동시키느냐에 절대적으로 의존한다.** 자극이 변동시키지 않는 차원은 RDM 에 드러나지 않는다 — 이것이 03·02 장의 "자극 의존성" 경고로 이어진다. ◇

</details>

**논문 비평.** Yamins & DiCarlo (2016) 식으로 "CNN 심층층이 IT 발화를 선형 예측한다"는 결과를 근거로 "CNN 과 IT 는 같은 표상을 갖는다"고 결론짓는 논문을 비평하라. 최소 두 가지 추론 비약을 지적하라.

<details><summary>해설</summary>

(1) **선형 예측가능성 ≠ 동일성**: A 가 B 를 선형 예측한다는 것은 B 의 정보가 A 에 *포함*됨을 뜻할 뿐, A=B 가 아니다. A 는 B 에 없는 표상 차원(텍스처 편향 등)을 추가로 가질 수 있고, 비대칭(B→A 예측은 약함)이 흔히 관찰된다. (2) **자극 집합 편향**: 정렬 점수는 사용된 이미지 집합에 조건적이다. 자연 이미지에서의 높은 정렬이 적대적/분포 외 이미지로 일반화된다는 보장이 없다 — 오히려 적대적 취약성이 발산의 증거다. (3) **메커니즘 무관**: 표상 정렬은 두 시스템이 같은 *계산 과정*으로 그 표상에 도달함을 함의하지 않는다(인과 개입 없음). 비판은 "정렬은 강하지만, 정렬의 범위·방향·인과는 미해결"로 정식화해야 한다. ◇

</details>

---

<div align="center">

[◀ 이전: 자기표상과 의식](../ch4-self-model/04-self-representation-and-consciousness.md) · [📚 README](../README.md) · [다음: 유사성의 한계 ▶](02-limits-of-similarity.md)

</div>
