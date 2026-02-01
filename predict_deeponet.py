"""
DeepONet Prediction Script
使用训练好的 DeepONet 模型进行预测
"""

import torch
import numpy as np
import os
import argparse
from DeepONet.model import DeepONet
from utils import denormalize, visualize_3d_results, visualize_contour, save_prediction_results


class DeepONetPredictor:
    """DeepONet 预测器"""

    def __init__(self,
                 model_path: str = './checkpoints/deeponet/best_model.pth',
                 norm_params_path: str = './checkpoints/deeponet/normalization_params.npz',
                 device: str = 'cuda'):
        """
        初始化预测器

        Args:
            model_path: 模型路径
            norm_params_path: 归一化参数路径
            device: 设备
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        # 加载归一化参数
        print(f"Loading normalization parameters from {norm_params_path}...")
        params = np.load(norm_params_path)
        self.branch_mean = params['branch_mean']
        self.branch_std = params['branch_std']
        self.trunk_mean = params['trunk_mean']
        self.trunk_std = params['trunk_std']
        self.output_mean = params['output_mean']
        self.output_std = params['output_std']

        # 加载模型
        print(f"Loading model from {model_path}...")
        checkpoint = torch.load(model_path, map_location=self.device)

        # 从检查点获取配置
        config = checkpoint.get('config', {})

        self.model = DeepONet(
            branch_input_dim=config.get('branch_input_dim', 1),
            trunk_input_dim=config.get('trunk_input_dim', 3),
            output_dim=config.get('output_dim', 10),
            hidden_dim=config.get('hidden_dim', 128),
            num_layers=config.get('num_layers', 5),
            basis_functions=config.get('basis_functions', 100),
            activation=config.get('activation', 'tanh'),
            dropout=config.get('dropout', 0.1)
        ).to(self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        print("Model loaded successfully!")
        print(f"Model trained for {checkpoint['epoch']} epochs")
        print(f"Best validation loss: {checkpoint['val_loss']:.6f}")

    def predict(self, load: float, coordinates: np.ndarray) -> dict:
        """
        预测应力应变

        Args:
            load: 载荷值 (MPa)
            coordinates: 坐标 (N, 3)

        Returns:
            预测结果字典
        """
        print(f"\nPredicting for load = {load:.1f} MPa...")
        print(f"Number of points: {len(coordinates)}")

        n_points = len(coordinates)

        # 准备输入
        branch_input = np.full((n_points, 1), load)

        # 归一化
        branch_input_norm = (branch_input - self.branch_mean) / (self.branch_std + 1e-8)
        trunk_input_norm = (coordinates - self.trunk_mean) / (self.trunk_std + 1e-8)

        # 转换为 Tensor
        branch_tensor = torch.FloatTensor(branch_input_norm).to(self.device)
        trunk_tensor = torch.FloatTensor(trunk_input_norm).to(self.device)

        # 预测
        with torch.no_grad():
            predictions_norm = self.model(branch_tensor, trunk_tensor)

        # 反归一化
        predictions = denormalize(predictions_norm, self.output_mean, self.output_std)

        # 组织结果
        results = {
            'load': load,
            'coordinates': coordinates,
            'stress': {
                'von_mises': predictions[:, 0],
                'max_principal': predictions[:, 1],
                'min_principal': predictions[:, 2],
                'mid_principal': predictions[:, 3],
                'pressure': predictions[:, 4],
                'inv3': predictions[:, 5]
            },
            'strain': {
                'max_principal': predictions[:, 6],
                'min_principal': predictions[:, 7],
                'mid_principal': predictions[:, 8],
                'mises': predictions[:, 9]
            }
        }

        # 打印统计
        print(f"\nPrediction Statistics:")
        print(f"  Von Mises Stress: {results['stress']['von_mises'].min():.2f} - "
              f"{results['stress']['von_mises'].max():.2f} MPa "
              f"(Mean: {results['stress']['von_mises'].mean():.2f})")
        print(f"  Max Principal Stress: {results['stress']['max_principal'].min():.2f} - "
              f"{results['stress']['max_principal'].max():.2f} MPa")
        print(f"  Mises Strain: {results['strain']['mises'].min():.6f} - "
              f"{results['strain']['mises'].max():.6f}")

        return results


def main():
    parser = argparse.ArgumentParser(description='DeepONet Prediction')
    parser.add_argument('--model', type=str, default='./checkpoints/deeponet/best_model.pth',
                        help='Model path')
    parser.add_argument('--norm_params', type=str, default='./checkpoints/deeponet/normalization_params.npz',
                        help='Normalization parameters path')
    parser.add_argument('--coords', type=str, default='./extracted_data/example_coordinates.npy',
                        help='Coordinates file path')
    parser.add_argument('--loads', type=float, nargs='+', default=[150, 200, 250, 300, 350],
                        help='Load values to predict')
    parser.add_argument('--output_dir', type=str, default='./predictions/deeponet',
                        help='Output directory')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda or cpu)')

    args = parser.parse_args()

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 创建预测器
    predictor = DeepONetPredictor(
        model_path=args.model,
        norm_params_path=args.norm_params,
        device=args.device
    )

    # 加载坐标
    print(f"\nLoading coordinates from {args.coords}...")
    coordinates = np.load(args.coords)
    print(f"Loaded {len(coordinates)} points")

    # 预测
    print(f"\n{'=' * 60}")
    print("Starting Predictions with DeepONet")
    print(f"{'=' * 60}")

    for load in args.loads:
        print(f"\n{'-' * 60}")
        print(f"Processing Load = {load:.1f} MPa")
        print(f"{'-' * 60}")

        # 预测
        results = predictor.predict(load, coordinates)

        # 可视化
        visualize_3d_results(
            coordinates,
            results['stress'],
            results['strain'],
            load,
            os.path.join(args.output_dir, f'3d_load_{load:.1f}.png')
        )

        visualize_contour(
            coordinates,
            results['stress'],
            results['strain'],
            load,
            os.path.join(args.output_dir, f'contour_load_{load:.1f}.png')
        )

        # 保存结果
        save_prediction_results(
            coordinates,
            results['stress'],
            results['strain'],
            load,
            os.path.join(args.output_dir, f'results_load_{load:.1f}.npz')
        )

    print(f"\n{'=' * 60}")
    print("All predictions completed!")
    print(f"Results saved to: {args.output_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()