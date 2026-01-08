# 🐱🐶 Cats and Dogs CNN 분류 과제

##  과제 개요
본 과제는 **cats_and_dogs_small 데이터셋**을 사용하여  
**CNN(Convolutional Neural Network)** 모델로 고양이와 개 이미지를 분류하는 것을 목표로 한다.

- 데이터 분할: `train / validation / test`
- 모델: PyTorch 기반 CNN
- 참고 자료  
  - 데이터 분할: 강사님 노션 (cats_and_dogs_small)  
  - CNN 구조: 꽃 분류 실습 코드 참고

---

##  데이터셋 구조

데이터는 다음과 같은 디렉터리 구조로 구성하였다.<br>
cats_and_dogs_small/

├── train/

│ ├── cats/

│ └── dogs/

├── validation/

│ ├── cats/
│ └── dogs/

└── test/

├── cats/
└── dogs/

---

- `ImageFolder` 구조를 사용하여 **폴더 이름을 클래스 라벨로 자동 인식**
- 추가적인 라벨 파일 없이 이미지 폴더 구조만으로 학습 가능

---

## 🛠 개발 환경

- OS: Windows
- Python: 3.9
- Framework: PyTorch
- 주요 라이브러리
  - torch
  - torchvision
  - matplotlib
  - numpy
  - pillow

> ⚠ `.venv`, 데이터셋 폴더는 GitHub에 업로드하지 않도록 `.gitignore` 처리

---

## 🔄 데이터 전처리

- 이미지 크기: `150 × 150`
- RGB 이미지 사용
- 정규화: `pixel / 255.0`
- DataLoader를 이용한 배치 처리

```
python
transforms.Compose([
    transforms.Resize((150, 150)),
    transforms.ToTensor(),
])
```
## 🧠 CNN 모델 구조
Input (3 × 150 × 150)

 ↓
Conv2D(3 → 32) + ReLU

 ↓
MaxPool2D

 ↓
Conv2D(32 → 64) + ReLU

 ↓
MaxPool2D

 ↓
Flatten

 ↓
Fully Connected Layers

 ↓
Output (2 classes: cats, dogs)

- 손실 함수: CrossEntropyLoss

- 옵티마이저: Adam

- 출력 클래스: 2 (cats, dogs)

---
## 🚀 학습 과정

Batch size: 32

Epochs: 설정값 기준 학습

Device: CPU (GPU 사용 가능 시 자동 전환)

학습 중 출력 예시:

Epoch [1/10]
Train Loss: 0.68
Validation Accuracy: 72%
---
## 📊 결과 확인

학습 데이터와 검증 데이터에 대해 정확도 출력

모델이 정상적으로 고양이 / 개를 분류함을 확인

Classes: ['cats', 'dogs']
Train size: xxxx
Validation size: xxxx
---
## 📎 참고 사항
.venv, 대용량 라이브러리는 GitHub 업로드 금지

requirements.txt로 환경 공유 권장

데이터셋은 로컬에서만 관리

---
## ✨ 느낀 점
CNN을 직접 구현하며 이미지 분류 전체 흐름
(데이터 구조 → 전처리 → 모델 → 학습 → 평가)을 이해할 수 있었다.
