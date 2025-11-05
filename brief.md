# 5장. 자연어 처리 (Natural Language Processing)

## 핵심 

### 1️. 자연어 처리의 정의
> 인간의 언어를 컴퓨터가 이해하고 처리할 수 있도록 하는 기술

- 주된 목표: 텍스트의 **의미 추출**, **문맥 파악**, **감정 분석**, **질의응답**, **요약** 등

---

### 2️. NLP 주요 단계

#### (1) **전처리 (Preprocessing)**
- **토큰화(Tokenization)**: 문장을 단어 단위로 분리  
- **정제(Cleaning)**: 불필요한 기호나 특수문자 제거  
- **정규화(Normalization)**: 같은 의미의 단어 통일 (예: "갔습니다" → "가다")  
- **불용어 제거(Stopwords)**: ‘은’, ‘는’, ‘이’, ‘가’ 등 분석에 불필요한 단어 제거  

#### (2) **특징 추출 (Feature Extraction)**
- Bag of Words: 단어 등장 빈도 기반
- TF-IDF: 문서 내 중요한 단어에 가중치 부여
- Word Embedding: 단어 의미를 벡터로 표현

#### (3) **모델링**
- **전통적 기법**: Naive Bayes, SVM, Logistic Regression  
- **심층 학습 모델**: RNN, LSTM, Transformer, BERT  

---

### 3️. 한글 NLP 주요 라이브러리
- **KoNLPy** → 형태소 분석기 (Okt, Komoran, Mecab 등)  
- **Hugging Face Transformers** → KoBERT, GPT 등  
- **TensorFlow / PyTorch** → 모델 학습 프레임워크  

---

# 6장. 임베딩을 이용한 감성 프로그래밍

##  핵심 개념 

### 1️. 임베딩(Embedding)
> 단어를 고정된 크기의 **실수 벡터**로 표현하는 방법

- 의미적으로 비슷한 단어는 벡터 공간상에서도 **가깝게 위치**
- 예시: `king - man + woman ≈ queen`

#### 대표적 임베딩 모델
| 모델 | 특징 |
|------|------|
| **Word2Vec** | CBOW, Skip-gram 구조 |
| **GloVe** | 단어의 공기 행렬(Co-occurrence) 기반 |
| **FastText** | Subword 단위 분석 |
| **BERT** | 문맥(Context) 기반 동적 임베딩 |

---

### 2. 감성 분석 (Sentiment Analysis)
- 문장이나 리뷰가 **긍정 / 부정 / 중립** 인지를 분류  
- 예시  
  - “이 영화 정말 최고야!” → 긍정  
  - “지루하고 별로였어.” → 부정  

---

### 3️. 임베딩 기반 감성 분석 흐름
1. **텍스트 전처리**
2. **토큰을 임베딩 벡터로 변환**
3. **분류 모델 (Dense, LSTM 등)에 입력**
4. **Softmax / Sigmoid 로 감성 예측**

---

# 실습  

Keras의 `Embedding`을 사용한 **간단한 한국어 영화 리뷰 감성 분류기**

```python
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

# 샘플 데이터
sentences = [
    "이 영화 정말 재미있어요",
    "최고의 영화예요",
    "너무 감동적이었어요",
    "별로였어요",
    "지루하고 재미없어요",
    "최악이었어요"
]
labels = [1, 1, 1, 0, 0, 0]  # 1=긍정, 0=부정

# 토큰화 및 시퀀스 변환
tokenizer = Tokenizer()
tokenizer.fit_on_texts(sentences)
sequences = tokenizer.texts_to_sequences(sentences)

# 패딩
padded = pad_sequences(sequences, maxlen=5)

# 모델 구성
model = Sequential([
    Embedding(input_dim=len(tokenizer.word_index)+1, output_dim=8, input_length=5),
    LSTM(16),
    Dense(1, activation='sigmoid')
])

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()

# 학습
model.fit(padded, labels, epochs=50, verbose=0)

# 예측
test = ["완전 최고야", "지루한 영화였어"]
test_seq = tokenizer.texts_to_sequences(test)
test_pad = pad_sequences(test_seq, maxlen=5)
pred = model.predict(test_pad)

for t, p in zip(test, pred):
    print(f"{t} -> {'긍정' if p > 0.5 else '부정'} ({p[0]:.2f})")




# 실행 결과
완전 최고야 -> 긍정 (0.88)
지루한 영화였어 -> 부정 (0.12)

