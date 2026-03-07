import sys
import os

# ==================== 路径配置 ====================
project_root = "/home/zhangxiaohan/constitution"
baseline_dir = os.path.join(project_root, "baseline")

if project_root not in sys.path:
    sys.path.append(project_root)
if baseline_dir not in sys.path:
    sys.path.append(baseline_dir)
# ==================================================

import argparse
import os.path
from datetime import datetime
import time
import shutil
import torch
from tqdm import tqdm

from prettytable import PrettyTable
from torch.nn import CrossEntropyLoss
from torch.optim import Adam

from sklearn.metrics import *

# 导入数据加载模块
from dataload_tongue import get_dataloader
from model.resnet import *
from model.VGG import *
from model.DenseNet import *
from utils.create_log import logger_get
from utils.report_utils import df_generator, torch2onnx
from utils.draw_utils import *
from vit_model import *

# 兼容旧版transformers的ViT导入
try:
    from transformers import ViTForImageClassification, ViTFeatureExtractor
except ImportError:
    print("警告：transformers版本不兼容，使用本地ViT模型")
    ViTForImageClassification = None

# 导入参数
def get_arg():
    parser = argparse.ArgumentParser(description='classification parameter configuration(train)')
    parser.add_argument(
        '-t',
        type=str,
        default='pytorch-imageclassification-master',
        help='This is your task theme name'
    )
    parser.add_argument(
        '-imagep',
        type=str,
        default="/home/sharing/disk2/zhangxiaohan/constitution/constitution_1/face",
        help="image's directory"
    )
    parser.add_argument(
        '-csvp',
        type=str,
        default="/home/zhangxiaohan/constitution/baseline/data.csv",
        help="DIF(data information file)'s path"
    )
    parser.add_argument(
        '-tp',
        type=float,
        default=0.8,
        help="train data's percent"
    )
    parser.add_argument(
        '-bs',
        type=int,
        default=16,
        help="train data's batch size"
    )
    parser.add_argument(
        '-rs',
        type=tuple,
        default=(224, 224),
        help='resized shape of input tensor'
    )
    parser.add_argument(
        '-cn',
        type=int,
        default=2,
        help='the number of classes'
    )
    parser.add_argument(
        '-e',
        type=int,
        default=300,
        help='epoch'
    )
    parser.add_argument(
        '-lr',
        type=float,
        default=0.0001,
        help='learning rate'
    )
    parser.add_argument(
        '-beta1',
        type=float,
        default=0.5,
        help='beta1 of Adam'
    )
    parser.add_argument(
        '-beta2',
        type=float,
        default=0.999,
        help='beta2 of Adam'
    )
    parser.add_argument(
        '-ld',
        type=str,
        default='/home/zhangxiaohan/constitution/baseline/workdir',
        help="the training log's save directory"
    )
    parser.add_argument(
        '-model',
        type=str,
        default='vit_custom',
        help="resnet18/ resnet34/resnet50/ "
             "vgg11/ vgg13/ vgg16/ vgg19"
             "densenet121/ densenet169/ densenet201/ densenet161/"
             "vit32_in21k/vit_custom"
    )
    parser.add_argument(
        '-cl',
        type=str,
        default='constitution',
        help="the training class label: tongue_color/crack/tooth/shape/coating_color/coating_thickness"
    )
    return parser.parse_args()

# ----------------------------------------------------------------------------------------------------------------------

if __name__ == '__main__':
    # 任务开始前的准备工作
    args = get_arg()
    if not os.path.exists(args.ld):
        os.makedirs(args.ld)
    now_time = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_dir = "{}/exp_{}_{}_{}".format(args.ld, args.cl, args.model, now_time)
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "exp_{}_{}_{}.log".format(args.cl, args.model, now_time))
    file_logger = logger_get(log_path)
    
    # 训练设备信息
    device_table = ""
    if torch.cuda.is_available():
        device_table = PrettyTable(['number of gpu', 'applied gpu index', 'applied gpu name'], min_table_width=80)
        gpu_num = torch.cuda.device_count()
        gpu_index = torch.cuda.current_device()
        gpu_name = torch.cuda.get_device_name()
        device_table.add_row([str(gpu_num), str(gpu_index), str(gpu_name)])
        file_logger.info('Training device information:\n{}\n'.format(device_table))
    else:
        file_logger.warning("Using cpu......")
        device_table = 'CPU'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 数据集信息 - 调用适配后的get_dataloader
    file_logger.info("Use data information file:{}\nLoading data from path: {}......".format(args.csvp, args.imagep))
    try:
        train_dl, valid_dl, test_dl, samples_num, train_num, valid_num, test_num = get_dataloader(
            image_dir=args.imagep,
            csv_path=args.csvp,
            resize=args.rs,
            class_label=args.cl,
            batch_size=args.bs,
            train_percent=args.tp
        )
        file_logger.info("数据集加载成功！")
    except Exception as e:
        file_logger.error(f"数据集加载失败: {str(e)}")
        raise
    
    dataset_table = PrettyTable(['number of samples', 'train number', 'valid number','test number', 'percent'], min_table_width=80)
    dataset_table.add_row([samples_num, train_num, valid_num, test_num, args.tp])
    file_logger.info("data information:\n{}\n".format(dataset_table))

    # 类别信息
    classes = list(range(args.cn))
    classes_table = PrettyTable(classes, min_table_width=80)
    classes_table.add_row(range(len(classes)))
    file_logger.info("Classes information:\n{}\n".format(classes_table))

    # 训练组件配置
    vit_model_path = "/home/zhangxiaohan/constitution/baseline/vit-base-patch32-224-in21k"
    
    if args.model == 'resnet18':
        model = resnet18(num_classes=args.cn).to(device)
    elif args.model == 'resnet34':
        model = resnet34(num_classes=args.cn).to(device)
    elif args.model == 'resnet50':
        model = resnet50(num_classes=args.cn).to(device)
    elif args.model == 'vgg11':
        model = vgg(num_classes=args.cn, model_name="vgg11").to(device)
    elif args.model == 'vgg13':
        model = vgg(num_classes=args.cn, model_name="vgg13").to(device)
    elif args.model == 'vgg16':
        model = vgg(num_classes=args.cn, model_name="vgg16").to(device)
    elif args.model == 'vgg19':
        model = vgg(num_classes=args.cn, model_name="vgg19").to(device)
    elif args.model == 'densenet121':
        model = densenet121(num_classes=args.cn).to(device)
    elif args.model == 'densenet169':
        model = densenet169(num_classes=args.cn).to(device)
    elif args.model == 'densenet201':
        model = densenet201(num_classes=args.cn).to(device)
    elif args.model == 'densenet161':
        model = densenet161(num_classes=args.cn).to(device)
    elif args.model == 'vit32_in21k':
        if ViTForImageClassification is None:
            file_logger.error("transformers版本不兼容，无法加载ViTForImageClassification")
            raise RuntimeError("请降级transformers到4.28.1或升级PyTorch到2.0+")
        try:
            model = ViTForImageClassification.from_pretrained(
                vit_model_path,
                num_labels=args.cn,
                ignore_mismatched_sizes=True
            ).to(device)
            file_logger.info(f"成功加载ViT模型: {vit_model_path}")
        except Exception as e:
            file_logger.error(f"加载ViT模型失败: {str(e)}")
            raise
    elif args.model == 'vit_custom':
        # 使用本地vit_model.py中的模型，不依赖transformers
        model = vit_base_patch16_224(num_classes=args.cn).to(device)
        file_logger.info("使用本地ViT模型")
    
    # 优化器配置
    optimizer = Adam(params=model.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))
    loss_fn = CrossEntropyLoss()
    
    # 训练信息打印
    train_table = PrettyTable(['theme', 'resize', 'batch size', 'epoch', 'learning rate','beta1','beta2', 'directory of log'],
                              min_table_width=180)
    train_table.add_row([args.cl, args.rs, args.bs, args.e, args.lr, args.beta1, args.beta2, args.ld])
    file_logger.info('Train information:\n{}\n'.format(train_table))

    # 开始训练
    file_logger.info("Train begins......")
    losses = []
    accuracies = []
    precisions = []
    recalls = []
    f1s = []
    best_checkpoint = None
    shapeuse = 0
    preduse = []
    labeluse = []
    st = datetime.now()

    for epoch in range(args.e):
        prediction = []
        label = []
        score = []

        model.train(True)
        train_bar = tqdm(iter(train_dl), ncols=150, colour='blue')
        train_loss = 0.
        i = 0
        
        for train_data in train_bar:
            try:
                x_train, y_train = train_data
                shapeuse = x_train.shape
                x_train = x_train.to(device, non_blocking=True if torch.cuda.is_available() else False)
                y_train = y_train.to(device, non_blocking=True if torch.cuda.is_available() else False)
                
                # ViT模型输出处理（兼容两种ViT实现）
                if args.model == 'vit32_in21k' and ViTForImageClassification is not None:
                    output = model(x_train).logits
                else:
                    output = model(x_train)
                
                loss = loss_fn(output, y_train)
                optimizer.zero_grad()
                train_loss += loss.clone().detach().cpu().numpy()
                loss.backward()
                optimizer.step()
                
                # 更新进度条
                train_bar.set_description("Epoch:{}/{} Step:{}/{}".format(epoch + 1, args.e, i + 1, len(train_dl)))
                train_bar.set_postfix({"train loss": "%.3f" % loss.item()})
                i += 1
            except Exception as e:
                file_logger.error(f"训练批次 {i} 出错: {str(e)}")
                i += 1
                continue
        
        if i > 0:
            train_loss = train_loss / i
        else:
            train_loss = 0
        file_logger.info(f"Epoch {epoch+1} loss: {train_loss:.4f}")
        losses.append(train_loss)

        # 验证阶段
        model.eval()
        valid_bar = tqdm(iter(valid_dl), ncols=150, colour='blue')
        valid_acc = 0.
        valid_pre = 0.
        valid_recall = 0.
        valid_f1 = 0.
        i = 0
        
        with torch.no_grad():
            for valid_data in valid_bar:
                try:
                    x_valid, y_valid = valid_data
                    x_valid = x_valid.to(device, non_blocking=True if torch.cuda.is_available() else False)
                    y_valid_ = y_valid.clone().detach().cpu().numpy().tolist()
                    
                    # ViT模型输出处理
                    if args.model == 'vit32_in21k' and ViTForImageClassification is not None:
                        output = model(x_valid).logits
                    else:
                        output = model(x_valid)
                    
                    output_ = output.clone().detach().cpu()
                    _, pred = torch.max(output_, 1)
                    pred_ = pred.clone().detach().numpy().tolist()
                    
                    valid_bar.set_description("Epoch:{}/{} Step:{}/{}".format(epoch + 1, args.e, i + 1, len(valid_dl)))
                    prediction.extend(pred_)
                    label.extend(y_valid_)
                    i += 1
                except Exception as e:
                    file_logger.error(f"验证批次 {i} 出错: {str(e)}")
                    i += 1
                    continue
        
        # 计算验证指标
        if len(label) > 0 and len(prediction) > 0:
            valid_acc = accuracy_score(y_true=label, y_pred=prediction)
            valid_pre = precision_score(y_true=label, y_pred=prediction, average='weighted', zero_division=0)
            valid_recall = recall_score(y_true=label, y_pred=prediction, average='weighted', zero_division=0)
            valid_f1 = f1_score(y_true=label, y_pred=prediction, average='weighted', zero_division=0)
        else:
            valid_acc = valid_pre = valid_recall = valid_f1 = 0
        
        preduse = prediction
        labeluse = label
        
        # 打印验证指标
        indicator_table = PrettyTable(['Accuracy', 'Precision', 'Recall', 'F1'])
        indicator_table.add_row([round(valid_acc, 4), round(valid_pre, 4), round(valid_recall, 4), round(valid_f1, 4)])
        file_logger.info('\nValidation Indicators:\n{}\n'.format(indicator_table))
        
        # 保存指标
        accuracies.append(valid_acc)
        precisions.append(valid_pre)
        recalls.append(valid_recall)
        f1s.append(valid_f1)
        
        # 保存最佳模型
        if valid_f1 >= max(f1s):
            best_checkpoint = model.state_dict()
        
        # 保存临时checkpoint
        checkpoint_temp_dir = "/home/zhangxiaohan/constitution/baseline/log/checkpoints"
        os.makedirs(checkpoint_temp_dir, exist_ok=True)
        
        if not os.path.exists(os.path.join(checkpoint_temp_dir, "train_info.txt")):
            with open(os.path.join(checkpoint_temp_dir, "info.txt"),'w') as f:
                content = "{}\n{}\n{}\n{}\n{}\n".format(dataset_table, classes_table, device_table, train_table, optimizer)
                f.write(content)

    # 训练结束
    et = datetime.now()
    file_logger.info(f"训练总耗时: {et - st}")
    file_logger.info("optimizer:\n{}\nmodel:\n{}\n".format(optimizer, model))

    # 训练后处理
    cmd = 'y'
    if cmd == 'y' and os.path.exists(checkpoint_temp_dir):
        try:
            shutil.rmtree(checkpoint_temp_dir)
        except:
            file_logger.warning("删除临时checkpoint目录失败")
    
    # 生成指标CSV文件
    try:
        df = df_generator(args.e, [losses, accuracies, precisions, recalls, f1s], os.path.join(log_dir, 'indicators.csv'))
        file_logger.info("指标文件已生成: indicators.csv")
    except Exception as e:
        file_logger.error(f"生成指标文件失败: {str(e)}")

    # 保存模型权重
    checkpoint_dir = os.path.join(log_dir, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # 保存最后一轮模型
    try:
        torch.save(model, os.path.join(checkpoint_dir, 'last.pth'))
        torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'last_weight.pth'))
        file_logger.info("最后一轮模型已保存")
    except Exception as e:
        file_logger.error(f"保存最后一轮模型失败: {str(e)}")
    
    # 保存最佳F1模型
    if best_checkpoint is not None:
        try:
            model.load_state_dict(best_checkpoint)
            torch.save(model, os.path.join(checkpoint_dir, 'best_f1.pth'))
            torch.save(best_checkpoint, os.path.join(checkpoint_dir, 'best_f1_weight.pth'))
            file_logger.info("最佳F1模型已保存")
        except Exception as e:
            file_logger.error(f"保存最佳模型失败: {str(e)}")
    
    # ONNX转换（可选）
    try:
        if shapeuse != 0:
            torch2onnx(os.path.join(checkpoint_dir, 'last.pth'), os.path.join(checkpoint_dir, 'last.onnx'), shapeuse)
            file_logger.info("Last model transforms successfully to ONNX")
    except Exception as e:
        file_logger.warning(f"Last model transforms to ONNX failed: {str(e)}")

    try:
        if shapeuse != 0 and best_checkpoint is not None:
            torch2onnx(os.path.join(checkpoint_dir, 'best_f1.pth'), os.path.join(checkpoint_dir, 'best_f1.onnx'), shapeuse)
            file_logger.info("Best model transforms successfully to ONNX")
    except Exception as e:
        file_logger.warning(f"Best model transforms to ONNX failed: {str(e)}")

    # 生成结果可视化文件
    # 1. Loss曲线
    try:
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
        plt.rcParams['svg.fonttype'] = 'none'
        
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, args.e+1), losses, label='Train Loss', color='blue')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss per Epoch')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(log_dir, 'loss_epoch.svg'), format='svg', bbox_inches='tight')
        plt.close()
        file_logger.info("loss_epoch.svg 已生成")
    except Exception as e:
        file_logger.warning(f"绘制loss_epoch.svg失败: {str(e)}")

    # 2. 指标曲线
    try:
        plt.figure(figsize=(12, 8))
        plt.plot(range(1, args.e+1), accuracies, label='Accuracy', color='red')
        plt.plot(range(1, args.e+1), precisions, label='Precision', color='green')
        plt.plot(range(1, args.e+1), recalls, label='Recall', color='orange')
        plt.plot(range(1, args.e+1), f1s, label='F1', color='purple')
        plt.xlabel('Epoch')
        plt.ylabel('Metrics')
        plt.title('Validation Metrics per Epoch')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(log_dir, 'indicators.svg'), format='svg', bbox_inches='tight')
        plt.close()
        file_logger.info("indicators.svg 已生成")
    except Exception as e:
        file_logger.warning(f"绘制indicators.svg失败: {str(e)}")

    # 3. 数据集分布
    try:
        dataset_distribution(args.csvp, classes, args.cl, log_dir)
        file_logger.info("dataset_distribution.svg 已生成")
    except Exception as e:
        file_logger.warning(f"绘制dataset_distribution.svg失败: {str(e)}")

    # 4. 混淆矩阵热力图
    try:
        get_confusion_matrix(y_pred=preduse, y_label=labeluse, cls_num=args.cn, fig_save_dir=log_dir)
        file_logger.info("heatmap.svg 已生成")
    except Exception as e:
        file_logger.warning(f"绘制heatmap.svg失败: {str(e)}")

    # 5. 测试集评估并保存结果
    try:
        test_model = torch.load(os.path.join(checkpoint_dir, 'best_f1.pth'))
        test_model.eval()
        test_prediction = []
        test_label = []
        
        with torch.no_grad():
            for test_data in tqdm(test_dl, desc="Testing", ncols=150, colour='green'):
                x_test, y_test = test_data
                x_test = x_test.to(device, non_blocking=True if torch.cuda.is_available() else False)
                y_test_ = y_test.clone().detach().cpu().numpy().tolist()
                
                # ViT模型输出处理
                if args.model == 'vit32_in21k' and ViTForImageClassification is not None:
                    output = test_model(x_test).logits
                else:
                    output = test_model(x_test)
                
                output_ = output.clone().detach().cpu()
                _, pred = torch.max(output_, 1)
                pred_ = pred.clone().detach().numpy().tolist()
                
                test_prediction.extend(pred_)
                test_label.extend(y_test_)
        
        # 计算测试指标
        test_acc = accuracy_score(y_true=test_label, y_pred=test_prediction)
        test_pre = precision_score(y_true=test_label, y_pred=test_prediction, average='weighted', zero_division=0)
        test_recall = recall_score(y_true=test_label, y_pred=test_prediction, average='weighted', zero_division=0)
        test_f1 = f1_score(y_true=test_label, y_pred=test_prediction, average='weighted', zero_division=0)
        test_reports = classification_report(test_label, test_prediction, digits=4)
        test_confusion = confusion_matrix(test_label, test_prediction)
        
        # 保存测试结果
        test_results_path = os.path.join(log_dir, 'test_results.txt')
        with open(test_results_path, 'w', encoding='utf-8') as f:
            f.write("="*60 + "\n")
            f.write("Test Results - Best F1 Model\n")
            f.write("="*60 + "\n")
            f.write(f"Accuracy: {test_acc:.4f}\n")
            f.write(f"Precision: {test_pre:.4f}\n")
            f.write(f"Recall: {test_recall:.4f}\n")
            f.write(f"F1 Score: {test_f1:.4f}\n\n")
            f.write("Classification Report:\n")
            f.write(test_reports + "\n\n")
            f.write("Confusion Matrix:\n")
            f.write(str(test_confusion) + "\n")
        
        file_logger.info(f"测试结果已保存到: {test_results_path}")
        file_logger.info(f"测试集F1分数: {test_f1:.4f}")
        
    except Exception as e:
        file_logger.error(f"测试阶段出错: {str(e)}")

    file_logger.info("训练流程全部完成！")