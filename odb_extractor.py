# -*- coding: utf-8 -*-
"""
ODB Data Extractor for Abaqus 2025
从 Abaqus ODB 文件中提取应力应变数据

使用方法:
    abaqus python odb_extractor.py
"""

import sys
import os
import re
from datetime import datetime

# 创建日志文件
log_file = None


def log_print(message):
    """同时打印到控制台和日志文件"""
    print(message)
    global log_file
    if log_file and not log_file.closed:
        try:
            log_file.write(message + '\n')
            log_file.flush()
        except:
            pass


def init_log():
    """初始化日志文件"""
    global log_file
    log_file = open('odb_extractor_log.txt', 'w', encoding='utf-8')


def close_log():
    """关闭日志文件"""
    global log_file
    if log_file and not log_file.closed:
        log_file.close()


init_log()

log_print("=" * 60)
log_print("ODB Data Extractor Starting...")
log_print(f"Time: {datetime.now()}")
log_print(f"Python: {sys.version}")
log_print(f"Working Dir: {os.getcwd()}")
log_print("=" * 60)

try:
    log_print("\n加载模块...")
    import numpy as np

    log_print(f"  numpy 已加载, 版本: {np.__version__}")

    from odbAccess import openOdb

    log_print("  odbAccess 已加载")

    import pickle

    log_print("  pickle 已加载")

    log_print("所有模块加载成功\n")

except Exception as e:
    log_print(f"\n致命错误: 模块加载失败")
    log_print(f"错误: {e}")
    import traceback

    log_print(traceback.format_exc())
    close_log()
    sys.exit(1)


class ODBDataExtractor:
    """ODB 文件数据提取和处理类"""

    def __init__(self, odb_dir, output_dir='./extracted_data'):
        """初始化"""
        log_print(f"初始化 ODBDataExtractor...")
        self.odb_dir = odb_dir
        self.output_dir = output_dir
        self.samples = {}

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            log_print(f"已创建输出目录: {output_dir}")

    def extract_load_from_filename(self, filename):
        """从文件名提取载荷值"""
        numbers = re.findall(r'\d+', filename)
        if not numbers:
            raise ValueError(f"无法从文件名提取数字: {filename}")

        number = int(numbers[0])
        load = float(number) / 10.0
        return load

    def read_odb_file(self, odb_path):
        """读取单个 ODB 文件"""
        log_print(f"  正在打开: {odb_path}")

        try:
            odb = openOdb(path=odb_path, readOnly=True)
        except Exception as e:
            log_print(f"  错误: 无法打开 ODB: {e}")
            raise

        data = None

        try:
            # 获取实例
            assembly = odb.rootAssembly
            instance_keys = list(assembly.instances.keys())
            log_print(f"  找到 {len(instance_keys)} 个实例")

            instance_name = instance_keys[0]
            instance = assembly.instances[instance_name]
            log_print(f"  实例名称: {instance_name}")

            # 获取步和帧
            step_keys = list(odb.steps.keys())
            log_print(f"  找到 {len(step_keys)} 个分析步")

            last_step = odb.steps[step_keys[-1]]
            last_frame = last_step.frames[-1]
            log_print(f"  使用分析步: {step_keys[-1]}, 帧数: {len(last_step.frames)}")

            # 提取节点坐标
            nodes = instance.nodes
            n_nodes = len(nodes)
            log_print(f"  节点数: {n_nodes}")

            coordinates = np.zeros((n_nodes, 3), dtype=np.float64)
            for i, node in enumerate(nodes):
                coordinates[i] = [node.coordinates[0], node.coordinates[1], node.coordinates[2]]

            log_print("  坐标已提取")

            # 检查场输出
            field_keys = list(last_frame.fieldOutputs.keys())
            log_print(f"  可用场输出: {field_keys}")

            # 提取应力
            if 'S' not in last_frame.fieldOutputs:
                raise ValueError("ODB 中未找到应力场 'S'")

            stress_field = last_frame.fieldOutputs['S']
            stress_values = stress_field.values
            n_stress = len(stress_values)
            log_print(f"  应力值数量: {n_stress}")

            stress_data = np.zeros((n_stress, 6), dtype=np.float64)

            for i in range(n_stress):
                sv = stress_values[i]
                stress_data[i, 0] = sv.mises if hasattr(sv, 'mises') else 0.0
                stress_data[i, 1] = sv.maxPrincipal if hasattr(sv, 'maxPrincipal') else 0.0
                stress_data[i, 2] = sv.minPrincipal if hasattr(sv, 'minPrincipal') else 0.0
                stress_data[i, 3] = sv.midPrincipal if hasattr(sv, 'midPrincipal') else 0.0
                stress_data[i, 4] = sv.press if hasattr(sv, 'press') else 0.0
                stress_data[i, 5] = sv.inv3 if hasattr(sv, 'inv3') else 0.0

            log_print("  应力数据已提取")

            # 提取应变
            strain_field_name = None
            for field_name in ['E', 'LE', 'PE', 'EE']:
                if field_name in last_frame.fieldOutputs:
                    strain_field_name = field_name
                    break

            if strain_field_name is None:
                raise ValueError("ODB 中未找到应变场 (E/LE/PE/EE)")

            log_print(f"  使用应变场: {strain_field_name}")

            strain_field = last_frame.fieldOutputs[strain_field_name]
            strain_values = strain_field.values
            n_strain = len(strain_values)
            log_print(f"  应变值数量: {n_strain}")

            strain_data = np.zeros((n_strain, 4), dtype=np.float64)

            for i in range(n_strain):
                ev = strain_values[i]
                strain_data[i, 0] = ev.maxPrincipal if hasattr(ev, 'maxPrincipal') else 0.0
                strain_data[i, 1] = ev.minPrincipal if hasattr(ev, 'minPrincipal') else 0.0
                strain_data[i, 2] = ev.midPrincipal if hasattr(ev, 'midPrincipal') else 0.0
                strain_data[i, 3] = ev.mises if hasattr(ev, 'mises') else 0.0

            log_print("  应变数据已提取")

            data = {
                'coordinates': coordinates,
                'stress': stress_data,
                'strain': strain_data,
                'n_nodes': n_nodes,
                'instance_name': instance_name
            }

        except Exception as e:
            log_print(f"  提取过程中出错: {e}")
            raise
        finally:
            odb.close()
            log_print("  ODB 已关闭")

        return data

    def process_all_samples(self):
        """处理所有 ODB 文件"""
        log_print("\n" + "=" * 60)
        log_print("搜索 ODB 文件...")
        log_print(f"目录: {self.odb_dir}")
        log_print(f"绝对路���: {os.path.abspath(self.odb_dir)}")

        if not os.path.exists(self.odb_dir):
            raise ValueError(f"目录不存在: {self.odb_dir}")

        all_files = os.listdir(self.odb_dir)
        odb_files = [f for f in all_files if f.endswith('.odb')]

        if not odb_files:
            log_print(f"警告: 在 {self.odb_dir} 中未找到 ODB 文件")
            log_print(f"目录中的文件总数: {len(all_files)}")
            log_print(f"前20个文件: {all_files[:20]}")
            raise ValueError(f"在 {self.odb_dir} 中未找到 ODB 文件")

        log_print(f"找到 {len(odb_files)} 个 ODB 文件")
        log_print("=" * 60)

        success_count = 0
        fail_count = 0

        for idx, odb_file in enumerate(sorted(odb_files)):
            log_print(f"\n[{idx + 1}/{len(odb_files)}] 处理: {odb_file}")

            try:
                load = self.extract_load_from_filename(odb_file)
                log_print(f"  提取载荷: {load} MPa")

                odb_path = os.path.join(self.odb_dir, odb_file)
                data = self.read_odb_file(odb_path)
                self.samples[load] = data

                log_print("  状态: 成功 ✓")
                success_count += 1

            except Exception as e:
                log_print("  状态: 失败 ✗")
                log_print(f"  错误: {e}")
                fail_count += 1
                import traceback
                log_print(traceback.format_exc())
                continue

        log_print("\n" + "=" * 60)
        log_print("处理汇总:")
        log_print(f"  成功: {success_count}")
        log_print(f"  失败: {fail_count}")
        log_print(f"  总计: {len(odb_files)}")

        if success_count > 0:
            loads = sorted(self.samples.keys())
            log_print(f"  提取的载荷数量: {len(loads)}")
            log_print(f"  载荷范围: {min(loads)} - {max(loads)} MPa")

        log_print("=" * 60)

        return self.samples

    def prepare_training_data(self):
        """准备训练数据"""
        log_print("\n准备训练数据...")

        if not self.samples:
            raise ValueError("未加载样本")

        loads = []
        coordinates_list = []
        stress_list = []
        strain_list = []

        for load in sorted(self.samples.keys()):
            data = self.samples[load]
            n_points = len(data['coordinates'])

            loads.extend([load] * n_points)
            coordinates_list.append(data['coordinates'])
            stress_list.append(data['stress'])
            strain_list.append(data['strain'])

        branch_input = np.array(loads, dtype=np.float64).reshape(-1, 1)
        trunk_input = np.vstack(coordinates_list)
        stress_output = np.vstack(stress_list)
        strain_output = np.vstack(strain_list)
        output = np.hstack([stress_output, strain_output])

        log_print(f"  载荷输入形状: {branch_input.shape}")
        log_print(f"  坐标输入形状: {trunk_input.shape}")
        log_print(f"  输出形状: {output.shape}")
        log_print(f"  总数据点: {len(branch_input)}")

        return branch_input, trunk_input, output

    def save_data(self, branch_input, trunk_input, output):
        """保存数据"""
        log_print("\n保存数据...")

        # NPZ 文件
        npz_path = os.path.join(self.output_dir, 'training_data.npz')
        np.savez_compressed(
            npz_path,
            branch_input=branch_input,
            trunk_input=trunk_input,
            output=output,
            load_values=np.array(sorted(self.samples.keys()))
        )
        log_print(f"  已保存: {npz_path}")

        # Pickle 文件
        pickle_path = os.path.join(self.output_dir, 'samples.pkl')
        with open(pickle_path, 'wb') as f:
            pickle.dump(self.samples, f)
        log_print(f"  已保存: {pickle_path}")

        # 示例坐标
        example_load = sorted(self.samples.keys())[0]
        example_coords = self.samples[example_load]['coordinates']
        coords_path = os.path.join(self.output_dir, 'example_coordinates.npy')
        np.save(coords_path, example_coords)
        log_print(f"  已保存: {coords_path}")

        # 元数据
        metadata = {
            'n_samples': len(self.samples),
            'load_values': sorted(self.samples.keys()),
            'n_nodes': self.samples[example_load]['n_nodes'],
            'output_dimensions': {
                'stress': ['von_mises', 'max_principal', 'min_principal',
                           'mid_principal', 'pressure', 'inv3'],
                'strain': ['max_principal', 'min_principal',
                           'mid_principal', 'mises']
            }
        }
        metadata_path = os.path.join(self.output_dir, 'metadata.pkl')
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata, f)
        log_print(f"  已保存: {metadata_path}")

        log_print("\n所有数据保存成功!")


def main():
    """主函数"""
    log_print("\n" + "=" * 60)
    log_print("ODB 数据提取器 - 主程序")
    log_print("=" * 60)

    # 配置
    ODB_DIR = '.'
    OUTPUT_DIR = './extracted_data'

    log_print("\n配置:")
    log_print(f"  ODB 目录: {ODB_DIR} (当前目录)")
    log_print(f"  输出目录: {OUTPUT_DIR}")
    log_print(f"  当前工作目录: {os.getcwd()}")

    try:
        extractor = ODBDataExtractor(ODB_DIR, OUTPUT_DIR)

        # 处理样本
        samples = extractor.process_all_samples()

        if not samples:
            log_print("\n错误: 未成功处理任何样本")
            close_log()
            sys.exit(1)

        # 准备数据
        branch_input, trunk_input, output = extractor.prepare_training_data()

        # 保存数据
        extractor.save_data(branch_input, trunk_input, output)

        log_print("\n" + "=" * 60)
        log_print("成功: 数据提取完成! ✓")
        log_print("=" * 60)
        log_print(f"\n脚本执行完成时间: {datetime.now()}")
        log_print("\n下一步操作:")
        log_print(f"   下一步将 '{OUTPUT_DIR}' 文件夹复制到 PyTorch 环境")

    except Exception as e:
        log_print("\n" + "=" * 60)
        log_print(f"致命错误: {e}")
        log_print("=" * 60)
        import traceback
        log_print(traceback.format_exc())
        close_log()
        sys.exit(1)

    close_log()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n最外层捕获错误: {e}")
        import traceback

        traceback.print_exc()
        close_log()
        sys.exit(1)