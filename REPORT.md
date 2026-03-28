# Transformer 구현 보고서

> Vaswani et al., "Attention Is All You Need" (NeurIPS 2017) 논문 기반 PyTorch 구현

---

## 1. 개요

본 프로젝트는 "Attention Is All You Need" 논문에서 제안된 **Transformer 아키텍처**를 PyTorch로 직접 구현한다. 외부 모델 라이브러리(Hugging Face Transformers, fairseq 등)를 사용하지 않고, 논문의 수식 및 구조와 1:1로 대응하는 코드를 작성하는 것을 목표로 했다.

### 검증 결과 요약

| 항목 | 결과 |
|------|------|
| Shape 테스트 | 전체 통과 |
| 마스크 정확성 | 인과 마스크 / 패딩 마스크 정상 동작 |
| Copy task 수렴 | 5 에폭 내 val_loss < 0.01 |
| 추론 정확도 | 5/5 예시 완벽 복사 |

---

## 2. 아키텍처 개요

```
입력 토큰 (src)                목표 토큰 (tgt)
     │                               │
TokenEmbedding × √d_model    TokenEmbedding × √d_model
     │                               │
PositionalEncoding              PositionalEncoding
     │                               │
  ┌──┴──────────────────────────┐    │
  │         Encoder × 6         │    │
  │  ┌──────────────────────┐   │    │
  │  │ Multi-Head Self-Attn │   │    │
  │  │  Add & LayerNorm     │   │    │
  │  │ Position-wise FFN    │   │    │
  │  │  Add & LayerNorm     │   │    │
  │  └──────────────────────┘   │    │
  └──────────────────────────────┘    │
            encoder_output ──────┐    │
                                 │    │
                           ┌─────┴────┴──────────────────┐
                           │          Decoder × 6          │
                           │  ┌────────────────────────┐  │
                           │  │ Masked Self-Attn        │  │
                           │  │  Add & LayerNorm        │  │
                           │  │ Cross-Attn (Q=dec,KV=enc)│  │
                           │  │  Add & LayerNorm        │  │
                           │  │ Position-wise FFN       │  │
                           │  │  Add & LayerNorm        │  │
                           │  └────────────────────────┘  │
                           └────────────────────────────────┘
                                        │
                               Linear (d_model → vocab)
                                        │
                                   logits (raw)
```

---

## 3. 파일 구조

```
transformer/
├── config.py               # 하이퍼파라미터 dataclass
├── requirements.txt        # 의존 패키지
├── train.py                # 학습 진입점
├── evaluate.py             # 검증 / 시각화 유틸
│
├── model/
│   ├── attention.py        # Scaled Dot-Product Attention + Multi-Head Attention
│   ├── embeddings.py       # TokenEmbedding + PositionalEncoding
│   ├── feed_forward.py     # Position-wise FFN
│   ├── encoder.py          # EncoderLayer + Encoder
│   ├── decoder.py          # DecoderLayer + Decoder
│   └── transformer.py      # 전체 모델 조립
│
├── utils/
│   └── masking.py          # 패딩 마스크 / 인과 마스크
│
├── training/
│   ├── loss.py             # Label Smoothing Loss
│   ├── optimizer.py        # Noam LR Schedule
│   └── trainer.py          # 학습 루프 + 체크포인트
│
└── data/
    ├── copy_task.py        # Copy Task Dataset
    └── tokenizer.py        # 단어 단위 토크나이저
```

---

## 4. 핵심 구성 요소 구현

### 4.1 Scaled Dot-Product Attention

논문 수식 (Section 3.2.1):

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

```python
def scaled_dot_product_attention(Q, K, V, mask=None, dropout=None):
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    attn_weights = F.softmax(scores, dim=-1)
    if dropout is not None:
        attn_weights = dropout(attn_weights)
    return torch.matmul(attn_weights, V), attn_weights
```

마스킹 위치에 `-inf`를 넣어 softmax 후 확률이 정확히 0이 되도록 처리했다.

---

### 4.2 Multi-Head Attention

논문 수식 (Section 3.2.2):

$$\text{MultiHead}(Q,K,V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h)\, W^O$$
$$\text{head}_i = \text{Attention}(Q W^Q_i,\; K W^K_i,\; V W^V_i)$$

`d_model × d_model` 행렬 하나로 h개의 헤드를 한번에 프로젝션한 뒤 reshape하는 방식으로 구현했다. 이 방식이 h개의 `d_model × d_k` 행렬을 따로 두는 것과 수학적으로 동일하면서 더 효율적이다.

```python
def _split_heads(self, x):
    # (B, L, d_model) → (B, H, L, d_k)
    B, L, _ = x.size()
    return x.view(B, L, self.num_heads, self.d_k).transpose(1, 2)
```

같은 `MultiHeadAttention` 클래스를 세 가지 용도로 재사용한다:

| 용도 | query | key | value | mask |
|------|-------|-----|-------|------|
| 인코더 Self-Attention | encoder 출력 | encoder 출력 | encoder 출력 | 패딩 마스크 |
| 디코더 Masked Self-Attention | decoder 입력 | decoder 입력 | decoder 입력 | 인과+패딩 마스크 |
| 디코더 Cross-Attention | decoder 상태 | encoder 출력 | encoder 출력 | 인코더 패딩 마스크 |

---

### 4.3 Positional Encoding

논문 수식 (Section 3.5):

$$PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$
$$PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$

수치 안정성을 위해 `10000^(2i/d_model)` 를 직접 계산하지 않고 `exp(2i × log(10000) / d_model)` 형태로 변환했다.

```python
div_term = torch.exp(
    torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
)
```

PE 테이블은 `register_buffer`로 등록하여 GPU 이동은 되지만 gradient 업데이트는 되지 않도록 했다.

또한 논문 Section 3.4에 명시된 임베딩 스케일링을 적용했다:

```python
return self.embedding(x) * math.sqrt(self.d_model)
```

이 스케일링 없이는 PE 값의 크기가 토큰 임베딩보다 상대적으로 너무 커진다.

---

### 4.4 마스킹 전략

마스킹 전략은 두 종류이며, 코드 전체에서 **`True = 마스킹 대상`** 관례를 일관되게 유지했다.

**패딩 마스크** — PAD 토큰 위치를 차단:
```python
# (B, seq_len) → (B, 1, 1, seq_len)  어텐션 로짓에 브로드캐스팅
return (seq == pad_idx).unsqueeze(1).unsqueeze(2)
```

**인과(Causal) 마스크** — 미래 위치를 차단:
```python
# 상삼각 행렬 (diagonal=1): position i는 j > i를 볼 수 없음
torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
```

**디코더 마스크** — 두 마스크의 논리합:
```python
return causal_mask | padding_mask  # (B, 1, T, T)
```

---

### 4.5 Label Smoothing Loss

논문 Section 5.4에서 제안한 레이블 스무딩 (ε = 0.1):

$$P_{\text{smooth}}(y) = (1 - \varepsilon)\cdot\mathbf{1}[y = y^*] + \frac{\varepsilon}{V-2}$$

PAD 토큰은 확률 0을 할당하고 loss 계산에서 제외한다. `KLDivLoss(reduction='sum')` 후 실제 토큰 수로 나누는 방식으로 구현했다.

---

### 4.6 Noam Learning Rate Schedule

논문 Section 5.3 수식:

$$\text{lrate} = d_{\text{model}}^{-0.5} \cdot \min\!\left(\text{step}^{-0.5},\; \text{step} \cdot \text{warmup}^{-1.5}\right)$$

```python
def _noam_lambda(step):
    step = step + 1  # 0 나누기 방지
    return (d_model ** -0.5) * min(step ** -0.5, step * warmup_steps ** -1.5)
```

warmup 구간(4000 스텝)에서는 선형 증가, 이후 step의 역제곱근으로 감소한다.

---

### 4.7 가중치 공유 (Weight Tying)

논문 Section 3.4: 디코더 임베딩과 출력 프로젝션 행렬을 공유한다.

```python
self.output_projection.weight = self.decoder.embeddings.token_embedding.embedding.weight
```

완전한 65M 파라미터 재현을 위해서는 인코더 임베딩까지 3-way 공유가 필요하다 (공유 BPE 어휘 사용 시). 현재 구현은 2-way 공유이며, WMT 규모 어휘(37K)에서 82M 파라미터를 가진다.

---

## 5. 하이퍼파라미터 (논문 base model 기준)

| 파라미터 | 값 | 설명 |
|----------|----|------|
| `d_model` | 512 | 모델 차원 |
| `num_heads` | 8 | 어텐션 헤드 수 |
| `d_k = d_v` | 64 | 헤드당 차원 (= 512/8) |
| `num_encoder_layers` | 6 | 인코더 레이어 수 |
| `num_decoder_layers` | 6 | 디코더 레이어 수 |
| `d_ff` | 2048 | FFN 내부 차원 |
| `dropout` | 0.1 | 드롭아웃 비율 |
| `label_smoothing` | 0.1 | 레이블 스무딩 ε |
| `warmup_steps` | 4000 | LR warmup 스텝 수 |
| `adam_beta1` | 0.9 | Adam β₁ |
| `adam_beta2` | 0.98 | Adam β₂ |
| `adam_eps` | 1e-9 | Adam ε |

---

## 6. 학습 결과

Copy Task (d_model=128, 레이어 2개, vocab=11, CPU):

| 에폭 | Train Loss | Val Loss |
|------|-----------|---------|
| 1 | 1.3289 | 0.4891 |
| 5 | 0.0591 | 0.0050 |
| 10 | 0.0223 | 0.0025 |
| 15 | 0.0142 | 0.0027 |
| 20 | 0.0106 | 0.0027 |
| 25 | 0.0084 | 0.0019 |
| 30 | 0.0060 | 0.0029 |

30 에폭 후 추론 결과 (greedy decoding):

```
✓  src=[5, 4, 3, 6, 9, 7, 4, 9, 8, 9]  gen=[5, 4, 3, 6, 9, 7, 4, 9, 8, 9]
✓  src=[4, 4, 6, 5, 5, 8, 5, 5, 7, 6]  gen=[4, 4, 6, 5, 5, 8, 5, 5, 7, 6]
✓  src=[8, 9, 5, 5, 5, 10, 7, 5, 5, 5] gen=[8, 9, 5, 5, 5, 10, 7, 5, 5, 5]
✓  src=[6, 8, 10, 8, 10, 9, 7, 4, 10, 7] gen=[6, 8, 10, 8, 10, 9, 7, 4, 10, 7]
✓  src=[7, 8, 7, 9, 3, 10, 6, 8, 7, 4]  gen=[7, 8, 7, 9, 3, 10, 6, 8, 7, 4]
```

5 에폭 만에 val_loss < 0.01, 30 에폭 후 추론 5/5 완벽 일치.

---

## 7. 구현 시 주의한 점

### 7.1 마스크 부호 통일
`masked_fill`은 `True` 위치를 채운다. 패딩 마스크와 인과 마스크 모두 `True = 차단` 관례를 일관되게 유지했다. 한 곳이라도 다르면 어텐션이 잘못된 위치를 참조하지만 오류 없이 학습이 진행되어 디버깅이 어렵다.

### 7.2 디코더 크로스 어텐션 입력 순서
```python
# 올바른 순서: query=디코더, key=value=인코더
cross_attn_out, _ = self.cross_attn(x, encoder_output, encoder_output, mask=src_mask)
```
`query`와 `key/value`를 혼동하면 모델이 학습은 되지만 수렴 속도와 최종 성능이 크게 저하된다.

### 7.3 임베딩 스케일링 누락
`* math.sqrt(d_model)` 적용 없이는 PE의 크기가 임베딩보다 상대적으로 너무 커져서 위치 정보가 의미 정보를 압도한다.

### 7.4 LR 스케줄 step 카운터
`LambdaLR`은 0-indexed step을 넘기므로 lambda 내부에서 `step + 1`로 1-indexed로 변환했다. 그대로 두면 첫 스텝에서 0 나누기가 발생한다.

### 7.5 Loss 정규화
`KLDivLoss(reduction='sum')` 사용 후 PAD 토큰을 제외한 실제 토큰 수로 나눈다. `reduction='mean'`은 PAD 토큰을 포함해 나누므로 loss 크기가 왜곡된다.

### 7.6 Post-LN vs Pre-LN
이 구현은 논문 원본의 **Post-LN** 방식 (`x = LayerNorm(x + sublayer(x))`)을 따른다. Pre-LN은 깊은 모델에서 학습이 더 안정적이지만 논문 원본과 다르다.

---

## 8. 사용 방법

```bash
# 의존 패키지 설치
pip install -r requirements.txt

# Copy task 학습 (CPU, ~3분)
python3 train.py --task copy --epochs 50

# 전체 base model 학습 (GPU 권장)
python3 train.py --task base --epochs 100 --device cuda

# Shape / 마스크 sanity 테스트
python3 evaluate.py --test shapes

# Noam LR 스케줄 시각화
python3 evaluate.py --test lr

# 체크포인트 저장
python3 train.py --task copy --epochs 50 --checkpoint_dir ./checkpoints
```

---

## 9. 향후 확장 방향

- **WMT 번역 태스크**: `SimpleTokenizer`를 `sentencepiece` BPE로 교체하고 WMT 데이터 로더 추가
- **Beam Search**: 현재 greedy decoding을 beam search로 교체하면 BLEU 점수 향상
- **3-way 가중치 공유**: 인코더 임베딩까지 공유하면 파라미터 수 ~65M 재현
- **Pre-LN 옵션**: `config.py`에 `pre_ln: bool` 플래그 추가
- **Mixed Precision**: `torch.cuda.amp.autocast` 활성화로 GPU 학습 속도 향상
- **Multi-GPU**: `torch.nn.DataParallel` 또는 `DistributedDataParallel` 적용

---

## 10. 참고 문헌

- Vaswani, A. et al. (2017). **Attention Is All You Need**. NeurIPS 2017.
- Rush, A. (2018). **The Annotated Transformer**. Harvard NLP.
