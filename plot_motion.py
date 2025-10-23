#!/usr/bin/env python3
"""
Motion Data Visualization Script
모션 데이터를 다양한 방식으로 시각화하는 스크립트
"""
import numpy as np
import matplotlib.pyplot as plt
import os
from matplotlib.animation import FuncAnimation
import matplotlib.patches as patches
from mpl_toolkits.mplot3d import Axes3D

def load_motion_data(results_path):
    """모션 데이터 로드"""
    results = np.load(results_path, allow_pickle=True).item()
    return results

def plot_joint_trajectories(motion, texts, save_path=None):
    """관절별 3D 궤적 시각화"""
    fig = plt.figure(figsize=(15, 10))
    
    for sample_idx in range(motion.shape[0]):
        sample_motion = motion[sample_idx]  # (22, 3, 120)
        
        # 3D 궤적 플롯
        ax = fig.add_subplot(2, 2, sample_idx*2 + 1, projection='3d')
        
        # 몇 개 주요 관절만 시각화 (너무 복잡하지 않게)
        key_joints = [0, 1, 4, 7, 10, 13, 16, 19]  # 주요 관절들
        colors = plt.cm.tab10(np.linspace(0, 1, len(key_joints)))
        
        for i, joint_idx in enumerate(key_joints):
            joint_traj = sample_motion[joint_idx]  # (3, 120)
            ax.plot(joint_traj[0], joint_traj[1], joint_traj[2], 
                   color=colors[i], label=f'Joint {joint_idx}', alpha=0.7)
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y') 
        ax.set_zlabel('Z')
        ax.set_title(f'Sample {sample_idx}: 3D Joint Trajectories\n"{texts[sample_idx]}"')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # 시간별 변화 플롯
        ax2 = fig.add_subplot(2, 2, sample_idx*2 + 2)
        
        # 주요 관절의 Y축(높이) 변화
        time_frames = np.arange(sample_motion.shape[2])
        for i, joint_idx in enumerate(key_joints):
            y_coords = sample_motion[joint_idx, 1, :]  # Y축 좌표
            ax2.plot(time_frames, y_coords, color=colors[i], 
                    label=f'Joint {joint_idx}', alpha=0.8)
        
        ax2.set_xlabel('Frame')
        ax2.set_ylabel('Y Coordinate (Height)')
        ax2.set_title(f'Sample {sample_idx}: Height Changes Over Time')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"궤적 플롯 저장: {save_path}")
    plt.show()

def plot_motion_statistics(motion, texts, save_path=None):
    """모션 통계 분석 시각화"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    for sample_idx in range(motion.shape[0]):
        sample_motion = motion[sample_idx]  # (22, 3, 120)
        
        # 관절별 이동 거리 계산
        movement = np.sqrt(np.sum(np.diff(sample_motion, axis=2)**2, axis=1))  # (22, 119)
        total_movement = np.sum(movement, axis=1)  # (22,)
        
        # 1. 관절별 총 이동량
        ax1 = axes[sample_idx, 0]
        bars = ax1.bar(range(22), total_movement, alpha=0.7, 
                      color=plt.cm.viridis(total_movement/total_movement.max()))
        ax1.set_xlabel('Joint Index')
        ax1.set_ylabel('Total Movement')
        ax1.set_title(f'Sample {sample_idx}: Movement per Joint\n"{texts[sample_idx]}"')
        ax1.grid(True, alpha=0.3)
        
        # 2. XYZ 좌표 분포
        ax2 = axes[sample_idx, 1]
        x_coords = sample_motion[:, 0, :].flatten()
        y_coords = sample_motion[:, 1, :].flatten()
        z_coords = sample_motion[:, 2, :].flatten()
        
        ax2.hist([x_coords, y_coords, z_coords], bins=30, alpha=0.7, 
                label=['X', 'Y', 'Z'], color=['red', 'green', 'blue'])
        ax2.set_xlabel('Coordinate Value')
        ax2.set_ylabel('Frequency')
        ax2.set_title(f'Sample {sample_idx}: Coordinate Distribution')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 시간에 따른 전체 활동량
        ax3 = axes[sample_idx, 2]
        frame_activity = np.sum(movement, axis=0)  # (119,)
        ax3.plot(range(119), frame_activity, linewidth=2, color='purple')
        ax3.fill_between(range(119), frame_activity, alpha=0.3, color='purple')
        ax3.set_xlabel('Frame')
        ax3.set_ylabel('Total Activity')
        ax3.set_title(f'Sample {sample_idx}: Activity Over Time')
        ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"통계 플롯 저장: {save_path}")
    plt.show()

def plot_pose_snapshots(motion, texts, frames_to_show=[0, 30, 60, 90], save_path=None):
    """특정 프레임의 포즈 스냅샷 시각화"""
    fig = plt.figure(figsize=(20, 10))
    
    for sample_idx in range(motion.shape[0]):
        sample_motion = motion[sample_idx]  # (22, 3, 120)
        
        for frame_idx, frame in enumerate(frames_to_show):
            if frame >= sample_motion.shape[2]:
                continue
                
            ax = fig.add_subplot(2, len(frames_to_show), 
                               sample_idx * len(frames_to_show) + frame_idx + 1, 
                               projection='3d')
            
            # 해당 프레임의 모든 관절 위치
            frame_pose = sample_motion[:, :, frame]  # (22, 3)
            
            # 관절을 점으로 표시
            ax.scatter(frame_pose[:, 0], frame_pose[:, 1], frame_pose[:, 2], 
                      c=range(22), cmap='tab20', s=100, alpha=0.8)
            
            # 관절 번호 표시
            for joint_idx in range(22):
                ax.text(frame_pose[joint_idx, 0], frame_pose[joint_idx, 1], 
                       frame_pose[joint_idx, 2], str(joint_idx), fontsize=8)
            
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.set_title(f'Sample {sample_idx}, Frame {frame}\n"{texts[sample_idx]}"')
            
            # 축 범위 통일
            ax.set_xlim([-1, 1])
            ax.set_ylim([0, 2])
            ax.set_zlim([-1, 1])
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"포즈 스냅샷 저장: {save_path}")
    plt.show()

def main():
    """메인 실행 함수"""
    # 결과 파일 경로
    results_path = './save/humanml_trans_enc_512/samples_humanml_trans_enc_512_000200000_seed10/results.npy'
    
    # 데이터 로드
    print("모션 데이터 로딩 중...")
    results = load_motion_data(results_path)
    motion = results['motion']
    texts = results['text']
    
    print(f"로드된 데이터: {motion.shape}")
    print(f"텍스트: {texts}")
    
    # 출력 디렉토리 생성
    output_dir = './motion_plots'
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 관절 궤적 시각화
    print("\n1. 관절 궤적 시각화 중...")
    plot_joint_trajectories(motion, texts, 
                           save_path=os.path.join(output_dir, 'joint_trajectories.png'))
    
    # 2. 모션 통계 시각화
    print("\n2. 모션 통계 시각화 중...")
    plot_motion_statistics(motion, texts,
                          save_path=os.path.join(output_dir, 'motion_statistics.png'))
    
    # 3. 포즈 스냅샷 시각화
    print("\n3. 포즈 스냅샷 시각화 중...")
    plot_pose_snapshots(motion, texts,
                       save_path=os.path.join(output_dir, 'pose_snapshots.png'))
    
    print(f"\n모든 플롯이 {output_dir} 폴더에 저장되었습니다!")

if __name__ == "__main__":
    main()