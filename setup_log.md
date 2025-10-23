# Motion Diffusion Model 설정 과정 로그

## 환경 설정
- Branch: test/ghlee
- Conda Environment: mdm (Python 3.7)
- 작업 디렉토리: /home/ghlee/mdm/motion-diffusion-model

## 주요 설치 과정

### 1. 의존성 설치
```bash
pip install moviepy transformers
```

### 2. 데이터셋 설정
- HumanML3D: 29,228개 모션 파일, 29,232개 텍스트 파일
- KIT-ML: 7,815개 파일 (new_joints 폴더 구조 정리 완료)

### 3. SMPL Body Models
```bash
# 다운로드된 SMPL 파일들을 올바른 위치로 복사
cp models/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl body_models/smpl/SMPL_NEUTRAL.pkl
cp models/basicmodel_m_lbs_10_207_0_v1.1.0.pkl body_models/smpl/SMPL_MALE.pkl
cp models/basicmodel_f_lbs_10_207_0_v1.1.0.pkl body_models/smpl/SMPL_FEMALE.pkl
```

### 4. 추가 필요 파일들
- J_regressor_extra.npy (MMHuman3D에서 다운로드)
- J_regressor_h36m.npy
- smpl_mean_params.npz

### 5. 모델 파일들
- humanml_trans_enc_512 (CLIP 기반)
- humanml_trans_dec_512_bert (BERT 기반, 네트워크 이슈로 미사용)
- kit_trans_enc_512

### 6. Inference 명령어
```bash
cd /home/ghlee/mdm/motion-diffusion-model
python -m sample.generate --model_path ./save/humanml_trans_enc_512/model000200000.pt --num_samples 2 --num_repetitions 1
```

## 해결된 문제들
1. BERT 모델 네트워크 의존성 → CLIP 모델 사용으로 해결
2. SMPL 파일 부재 → 윈도우에서 scp로 전송하여 해결
3. KIT-ML 폴더 중복 구조 → mv 명령어로 정리
4. J_regressor_extra.npy 부재 → MMHuman3D에서 다운로드

## 다음 단계
1. MMHuman3D 파일들을 body_models/smpl/ 폴더에 배치
2. 최종 inference 테스트 실행

## 유용한 명령어들
```bash
# 환경 활성화
conda activate mdm

# 파일 개수 확인
find dataset/HumanML3D/new_joint_vecs -name "*.npy" | wc -l
find dataset/HumanML3D/texts -name "*.txt" | wc -l

# 모델 상태 확인
ls -la save/*/

# 에러 확인용
python -c "import torch; print(torch.__version__)"
```

---
작성일: $(date)
작성자: GitHub Copilot 대화 세션