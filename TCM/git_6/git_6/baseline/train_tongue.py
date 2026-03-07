# import argparse
# import os.path
# from datetime import datetime
# import time
# import shutil

# from prettytable import PrettyTable
# from torch.nn import CrossEntropyLoss
# from torch.optim import Adam
# from tqdm import tqdm  # 补充导入tqdm（原代码使用但未显示导入）

# from sklearn.metrics import *

# from dataload_tongue import get_dataloader
# from model.resnet import *
# from model.VGG import *
# from model.DenseNet import *
# # from try.grad_cam.vit_model import vit_base_patch16_224_in21k

# from utils.create_log import logger_get
# # from data.scatter.scatter_prepare import Classification_scatter_data
# from utils.report_utils import df_generator, torch2onnx
# from utils.draw_utils import *

# from transformers import ViTForImageClassification

# from vit_model import *
# import torch  # 确保导入torch

# # 导入参数
# def get_arg():
#     parser = argparse.ArgumentParser(description='classification parameter configuration(train)')
#     parser.add_argument(
#         '-t',
#         type=str,
#         default='pytorch-imageclassification-master',
#         help='This is your task theme name'
#     )
#     parser.add_argument(
#         '-imagep',
#         type=str,
#         default="/home/sharing/disk2/zhangxiaohan/constitution/constitution_1/face",
#         help="image's directory"
#     )
#     parser.add_argument(
#         '-csvp',
#         type=str,
#         default="/home/sharing/disk2/zhangxiaohan/constitution/baseline/data.csv",
#         help="DIF(data information file)'s path"
#     )
#     parser.add_argument(
#         '-tp',
#         type=float,
#         default=0.8,
#         help="train data's percent"
#     )
#     parser.add_argument(
#         '-bs',
#         type=int,
#         default=16,
#         help="train data's batch size"
#     )
#     parser.add_argument(
#         '-rs',
#         type=tuple,
#         default=(224, 224),
#         help='resized shape of input tensor'
#     )
#     parser.add_argument(
#         '-cn',
#         type=int,
#         default=2,
#         help='the number of classes'
#     )
#     parser.add_argument(
#         '-e',
#         type=int,
#         default=300,
#         help='epoch'
#     )
#     parser.add_argument(
#         '-lr',
#         type=float,
#         default=0.0001,
#         help='learning rate'
#     )
#     parser.add_argument(
#         '-beta1',
#         type=float,
#         default=0.5,
#         help='beta1 of Adam'
#     )
#     parser.add_argument(
#         '-beta2',
#         type=float,
#         default=0.999,
#         help='beta2 of Adam'
#     )
#     parser.add_argument(
#         '-ld',
#         type=str,
#         default='/home/zhangxiaohan/constitution/baseline/workdir',
#         help="the training log's save directory"
#     )

#     parser.add_argument(
#         '-model',
#         type=str,
#         default='vgg11',
#         help="resnet18/ resnet34/resnet50/ "
#              "vgg11/ vgg13/ vgg16/ vgg19"
#              "densenet121/ densenet169/ densenet201/ densenet161"
#     )

#     parser.add_argument(
#         '-cl',
#         type=str,
#         default='constitution',
#         help="the training class label: tongue_color/crack/tooth/shape/coating_color/coating_thickness"
#     )

#     return parser.parse_args()

# # ----------------------------------------------------------------------------------------------------------------------

# if __name__ == '__main__':
#     # 任务开始前的准备工作
#     args = get_arg()  # 得到参数Namespace
#     a = args.ld
#     if not os.path.exists(args.ld):
#         os.makedirs(args.ld)
#     now_time = time.strftime('%Y%m%d_%H%M%S', time.localtime())
#     log_dir = "{}/exp_{}_{}_{}".format(args.ld, args.cl, args.model, now_time)
#     os.makedirs(log_dir, exist_ok=True)
#     log_path = os.path.join(log_dir, "exp_{}_{}_{}.log".format(args.cl, args.model, now_time))
#     file_logger = logger_get(log_path)  # 获取logger
#     file_logger.info("Read csv file.......")

#     # 训练设备信息
#     device_table = ""
#     if torch.cuda.is_available():
#         device_table = PrettyTable(['number of gpu', 'applied gpu index', 'applied gpu name'], min_table_width=80)
#         gpu_num = torch.cuda.device_count()
#         gpu_index = torch.cuda.current_device()
#         gpu_name = torch.cuda.get_device_name()
#         device_table.add_row([str(gpu_num), str(gpu_index), str(gpu_name)])
#         file_logger.info('Training device information:\n{}\n'.format(device_table))
#     else:
#         file_logger.warning("Using cpu......")
#         device_table = 'CPU'
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# # ----------------------------------------------------------------------------------------------------------------------
#     # 数据集信息
#     file_logger.info("Use data information file:{}\nLoading data from path: {}......".format(args.csvp, args.imagep))
#     train_dl, valid_dl, test_dl, samples_num, train_num, valid_num, test_num = get_dataloader(args.imagep, args.csvp, args.rs,
#                                                                                               args.cl, args.bs, args.tp)
#     dataset_table = PrettyTable(['number of samples', 'train number', 'valid number', 'test number', 'percent'], min_table_width=80)
#     dataset_table.add_row([samples_num, train_num, valid_num, test_num, args.tp])
#     file_logger.info("data information:\n{}\n".format(dataset_table))
# # ----------------------------------------------------------------------------------------------------------------------
#     # 类别信息
#     classes = list(range(args.cn))
#     classes_table = PrettyTable(classes, min_table_width=80)
#     classes_table.add_row(range(len(classes)))
#     file_logger.info("Classes information:\n{}\n".format(classes_table))
# # ----------------------------------------------------------------------------------------------------------------------
#     # 训练组件配置
#     def create_model(model_name, num_classes, device):
#         """创建模型的辅助函数，统一管理模型初始化"""
#         if model_name == 'resnet18':
#             return resnet18(num_classes=num_classes).to(device)
#         elif model_name == 'resnet34':
#             return resnet34(num_classes=num_classes).to(device)
#         elif model_name == 'resnet50':
#             return resnet50(num_classes=num_classes).to(device)
#         elif model_name == 'vgg11':
#             return vgg(num_classes=num_classes, model_name="vgg11").to(device)
#         elif model_name == 'vgg13':
#             return vgg(num_classes=num_classes, model_name="vgg13").to(device)
#         elif model_name == 'vgg16':
#             return vgg(num_classes=num_classes, model_name="vgg16").to(device)
#         elif model_name == 'vgg19':
#             return vgg(num_classes=num_classes, model_name="vgg19").to(device)
#         elif model_name == 'densenet121':
#             return densenet121(num_classes=num_classes).to(device)
#         elif model_name == 'densenet169':
#             return densenet169(num_classes=num_classes).to(device)
#         elif model_name == 'densenet201':
#             return densenet201(num_classes=num_classes).to(device)
#         elif model_name == 'densenet161':
#             return densenet161(num_classes=num_classes).to(device)
#         elif model_name == 'vit16':
#             return ViTForImageClassification.from_pretrained(
#                 '/home/sharing/disk2/zhangxiaohan/constitution/code/vit-base-patch16-224',
#                 num_labels=num_classes,
#                 ignore_mismatched_sizes=True
#             ).to(device)
#         elif model_name == 'vit16_0725':
#             return vit_base_patch16_224(num_classes=num_classes).to(device)
#         elif model_name == 'vit1621k_0725':
#             return vit_base_patch16_224_in21k(num_classes=num_classes).to(device)
#         else:
#             raise ValueError(f"Unsupported model: {model_name}")

#     # 创建模型
#     model = create_model(args.model, args.cn, device)

#     optimizer = Adam(params=model.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))  # 修复beta2参数错误（原代码写的beta1）
#     loss_fn = CrossEntropyLoss()
#     train_table = PrettyTable(['theme', 'resize', 'batch size', 'epoch', 'learning rate', 'beta1', 'beta2', 'directory of log'],
#                               min_table_width=180)
#     train_table.add_row([args.cl, args.rs, args.bs, args.e, args.lr, args.beta1, args.beta2, args.ld])
#     file_logger.info('Train information:\n{}\n'.format(train_table))
# # ----------------------------------------------------------------------------------------------------------------------
#     # 开始训练
#     file_logger.info("Train begins......")
#     losses = []
#     accuracies = []
#     precisions = []
#     recalls = []
#     f1s = []
#     best_checkpoint = None  # 初始化改为None
#     best_model_full = None  # 保存完整的最佳模型（用于ViT）
#     shapeuse = 0
#     preduse = 0
#     labeluse = 0
#     st = datetime.now()

#     for epoch in range(args.e):
#         prediction = []
#         label = []
#         score = []

#         model.train(True)
#         train_bar = tqdm(iter(train_dl), ncols=150, colour='blue')
#         train_loss = 0.
#         i = 0
#         for train_data in train_bar:
#             x_train, y_train = train_data
#             shapeuse = x_train.shape
#             x_train = x_train.to(device)
#             y_train = y_train.to(device)
            
#             # 处理ViT模型的输出（logits）
#             if args.model.startswith('vit'):
#                 output = model(x_train).logits
#             else:
#                 output = model(x_train)
            
#             loss = loss_fn(output, y_train)
#             optimizer.zero_grad()
#             train_loss += loss.clone().detach().cpu().numpy()
#             loss.backward()
#             optimizer.step()
#             train_bar.set_description("Epoch:{}/{} Step:{}/{}".format(epoch + 1, args.e, i + 1, len(train_dl)))
#             train_bar.set_postfix({"train loss": "%.3f" % loss.data})
#             i += 1
#         train_loss = train_loss / i if i > 0 else 0.  # 避免除0
#         file_logger.info("Epoch {} loss: {:.4f}".format(epoch + 1, train_loss))
#         losses.append(train_loss)

#         model.eval()  # 等价于model.train(False)
#         valid_bar = tqdm(iter(valid_dl), ncols=150, colour='blue')
#         valid_acc = 0.
#         valid_pre = 0.
#         valid_recall = 0.
#         valid_f1 = 0.
#         i = 0
#         with torch.no_grad():  # 验证阶段禁用梯度计算，节省内存
#             for valid_data in valid_bar:
#                 x_valid, y_valid = valid_data
#                 x_valid = x_valid.to(device)
#                 y_valid_ = y_valid.clone().detach().numpy().tolist()
                
#                 # 处理ViT模型的输出
#                 if args.model.startswith('vit'):
#                     output = model(x_valid).logits
#                 else:
#                     output = model(x_valid)
                
#                 output_ = output.clone().detach().cpu()
#                 _, pred = torch.max(output_, 1)
#                 pred_ = pred.clone().detach().numpy().tolist()
#                 output_ = output_.numpy().tolist()
#                 valid_bar.set_description("Epoch:{}/{} Step:{}/{}".format(epoch + 1, args.e, i + 1, len(valid_dl)))
#                 prediction.extend(pred_)
#                 label.extend(y_valid_)
#                 score.extend(output_)
#                 i += 1

#         # 计算验证集指标（添加zero_division避免报错）
#         if len(label) > 0 and len(prediction) > 0:
#             valid_acc = accuracy_score(y_true=label, y_pred=prediction)
#             valid_pre = precision_score(y_true=label, y_pred=prediction, average='weighted', zero_division=0)
#             valid_recall = recall_score(y_true=label, y_pred=prediction, average='weighted', zero_division=0)
#             valid_f1 = f1_score(y_true=label, y_pred=prediction, average='weighted', zero_division=0)
#         else:
#             valid_acc = valid_pre = valid_recall = valid_f1 = 0.
        
#         preduse = prediction
#         labeluse = label
#         # 验证阶段信息输出
#         indicator_table = PrettyTable(['Accuracy', 'Precision', 'Recall', 'F1'])
#         indicator_table.add_row([round(valid_acc, 4), round(valid_pre, 4), round(valid_recall, 4), round(valid_f1, 4)])
#         file_logger.info('\nValidation Indicators:\n{}\n'.format(indicator_table))
#         # 保存指标
#         accuracies.append(valid_acc)
#         precisions.append(valid_pre)
#         recalls.append(valid_recall)
#         f1s.append(valid_f1)
#         # 保存最好的f1指标的checkpoint
#         if valid_f1 >= max(f1s):
#             if args.model.startswith('vit'):
#                 # ViT模型直接保存完整模型（因为状态字典加载需要匹配的初始化参数）
#                 best_model_full = model  # 保存完整模型实例
#             else:
#                 # CNN模型保存状态字典（更高效）
#                 best_checkpoint = model.state_dict()
#             file_logger.info(f"Epoch {epoch + 1} - Best F1 updated to {valid_f1:.4f}")

#         # 保存每次的checkpoint
#         checkpoint_dir_temp = "/home/zhangxiaohan/constitution/baseline/checkpoint"
#         os.makedirs(checkpoint_dir_temp, exist_ok=True)
#         if not os.path.exists(os.path.join(checkpoint_dir_temp, "info.txt")):
#             with open(os.path.join(checkpoint_dir_temp, "info.txt"), 'w') as f:
#                 content = "{}\n{}\n{}\n{}\n{}\n".format(dataset_table, classes_table, device_table, train_table, optimizer)
#                 f.write(content)
#         torch.save(model.state_dict(), os.path.join(checkpoint_dir_temp, f"epoch_{epoch + 1}.pth"))

#     et = datetime.now()
#     train_time = (et - st).total_seconds() / 60  # 训练时间（分钟）
#     file_logger.info("Training finished! Total time: {:.2f} minutes".format(train_time))
#     file_logger.info("optimizer:\n{}\nmodel:\n{}\n".format(optimizer, model))
# # ----------------------------------------------------------------------------------------------------------------------
#     # 后续工作：生成报告、保存权重、绘图
#     # 生成指标DataFrame
#     df = df_generator(args.e, [losses, accuracies, precisions, recalls, f1s], os.path.join(log_dir, 'indicators.csv'))
#     # 保存权重
#     checkpoint_dir = os.path.join(log_dir, 'checkpoints')
#     os.makedirs(checkpoint_dir, exist_ok=True)
#     # 保存最后一次权重
#     torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'last_weight.pth'))
#     torch.save(model, os.path.join(checkpoint_dir, 'last.pth'))
#     # 保存最佳F1权重/模型
#     if args.model.startswith('vit'):
#         if best_model_full is not None:
#             # ViT模型保存完整模型
#             torch.save(best_model_full, os.path.join(checkpoint_dir, 'best_f1.pth'))
#             # 同时保存状态字典（可选）
#             torch.save(best_model_full.state_dict(), os.path.join(checkpoint_dir, 'best_f1_weight.pth'))
#         else:
#             file_logger.warning("No best checkpoint saved (no valid F1 score)")
#     else:
#         if best_checkpoint is not None:
#             # CNN模型保存状态字典和完整模型
#             torch.save(best_checkpoint, os.path.join(checkpoint_dir, 'best_f1_weight.pth'))
#             # 重建完整模型
#             best_model = create_model(args.model, args.cn, device)
#             best_model.load_state_dict(best_checkpoint)
#             torch.save(best_model, os.path.join(checkpoint_dir, 'best_f1.pth'))
#         else:
#             file_logger.warning("No best checkpoint saved (no valid F1 score)")


#     # 绘图
#     log_plot(df, log_dir)
#     dataset_distribution(args.csvp, classes, args.cl, log_dir)
#     # generate_feature('201509070028.jpg', args.rs, os.path.join(checkpoint_dir, 'best_f1.pth'), os.path.join(log_dir, 'feature_maps'))
#     get_confusion_matrix(y_pred=preduse, y_label=labeluse, cls_num=args.cn, fig_save_dir=log_dir)
# # -----------------------------------------------------------------------TEST-----------------------------------------------
#     file_logger.info("Start testing with best F1 model......")
#     # 加载最佳模型
#     best_model_path = os.path.join(checkpoint_dir, 'best_f1.pth')
#     if os.path.exists(best_model_path):
#         test_model = torch.load(best_model_path, weights_only=False).to(device)
#         test_model.eval()
#     else:
#         file_logger.warning("Best F1 model not found, use last model instead")
#         test_model = model.eval()

#     test_prediction = []
#     test_label = []
#     test_score = []

#     with torch.no_grad():  # 测试阶段禁用梯度计算
#         test_bar = tqdm(iter(test_dl), ncols=150, colour='green')
#         for test_data in test_bar:
#             x_test, y_test = test_data  # DataLoader返回批量数据，形状为(batch_size, C, H, W)（4维）
#             x_test = x_test.to(device)
#             y_test_ = y_test.clone().detach().numpy().tolist()
            
#             # 处理ViT模型的输出
#             if args.model.startswith('vit'):
#                 output = test_model(x_test).logits
#             else:
#                 output = test_model(x_test)
            
#             output_ = output.clone().detach().cpu()
#             _, pred = torch.max(output_, 1)
#             pred_ = pred.clone().detach().numpy().tolist()
#             output_ = output_.numpy().tolist()
            
#             test_prediction.extend(pred_)
#             test_label.extend(y_test_)
#             test_score.extend(output_)

#     # 计算测试集指标
#     if len(test_label) > 0 and len(test_prediction) > 0:
#         test_acc = accuracy_score(y_true=test_label, y_pred=test_prediction)
#         test_pre = precision_score(y_true=test_label, y_pred=test_prediction, average='weighted', zero_division=0)
#         test_recall = recall_score(y_true=test_label, y_pred=test_prediction, average='weighted', zero_division=0)
#         test_f1 = f1_score(y_true=test_label, y_pred=test_prediction, average='weighted', zero_division=0)
#         test_reports = classification_report(test_label, test_prediction, digits=4, zero_division=0)
#         test_confusion = confusion_matrix(test_label, test_prediction)
#     else:
#         test_acc = test_pre = test_recall = test_f1 = 0.
#         test_reports = "No test data or prediction results"
#         test_confusion = "No confusion matrix available"

#     # 测试阶段信息输出
#     test_indicator_table = PrettyTable(['Accuracy', 'Precision', 'Recall', 'F1'])
#     test_indicator_table.add_row([round(test_acc, 4), round(test_pre, 4), round(test_recall, 4), round(test_f1, 4)])
#     file_logger.info("TEST RESULTS")
#     file_logger.info('\nTest Indicators:\n{}\n'.format(test_indicator_table))
#     file_logger.info('\nClassification Report:\n{}\n'.format(test_reports))
#     file_logger.info('\nConfusion Matrix:\n{}\n'.format(test_confusion))

#     # 保存测试结果
#     test_result_path = os.path.join(log_dir, 'test_results.txt')
#     with open(test_result_path, 'w') as f:
#         f.write("Test Indicators:\n{}\n".format(test_indicator_table))
#         f.write("\nClassification Report:\n{}\n".format(test_reports))
#         f.write("\nConfusion Matrix:\n{}\n".format(test_confusion))
#     file_logger.info("Test results saved to: {}".format(test_result_path))


import argparse
import os.path
from datetime import datetime
import time
import shutil

from prettytable import PrettyTable
from torch.nn import CrossEntropyLoss
from torch.optim import Adam
from tqdm import tqdm  # 补充导入tqdm（原代码使用但未显示导入）

from sklearn.metrics import *

from dataload_tongue import get_dataloader
from model.resnet import *
from model.VGG import *
from model.DenseNet import *
# from try.grad_cam.vit_model import vit_base_patch16_224_in21k

from utils.create_log import logger_get
# from data.scatter.scatter_prepare import Classification_scatter_data
from utils.report_utils import df_generator, torch2onnx
from utils.draw_utils import *

from transformers import ViTForImageClassification

from vit_model import *
import torch  # 确保导入torch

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
        default="/home/sharing/disk2/zhangxiaohan/constitution/baseline/data.csv",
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
        default='densenet161',
        help="resnet18/ resnet34/resnet50/ "
             "vgg11/ vgg13/ vgg16/ vgg19"
             "densenet121/ densenet169/ densenet201/ densenet161"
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
    args = get_arg()  # 得到参数Namespace
    a = args.ld
    if not os.path.exists(args.ld):
        os.makedirs(args.ld)
    now_time = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_dir = "{}/exp_{}_{}_{}".format(args.ld, args.cl, args.model, now_time)
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "exp_{}_{}_{}.log".format(args.cl, args.model, now_time))
    file_logger = logger_get(log_path)  # 获取logger
    file_logger.info("Read csv file.......")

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
# ----------------------------------------------------------------------------------------------------------------------
    # 数据集信息
    file_logger.info("Use data information file:{}\nLoading data from path: {}......".format(args.csvp, args.imagep))
    train_dl, valid_dl, test_dl, samples_num, train_num, valid_num, test_num = get_dataloader(args.imagep, args.csvp, args.rs,
                                                                                              args.cl, args.bs, args.tp)
    dataset_table = PrettyTable(['number of samples', 'train number', 'valid number', 'test number', 'percent'], min_table_width=80)
    dataset_table.add_row([samples_num, train_num, valid_num, test_num, args.tp])
    file_logger.info("data information:\n{}\n".format(dataset_table))
# ----------------------------------------------------------------------------------------------------------------------
    # 类别信息
    classes = list(range(args.cn))
    classes_table = PrettyTable(classes, min_table_width=80)
    classes_table.add_row(range(len(classes)))
    file_logger.info("Classes information:\n{}\n".format(classes_table))
# ----------------------------------------------------------------------------------------------------------------------
    # 训练组件配置
    def create_model(model_name, num_classes, device):
        """创建模型的辅助函数，统一管理模型初始化"""
        if model_name == 'resnet18':
            return resnet18(num_classes=num_classes).to(device)
        elif model_name == 'resnet34':
            return resnet34(num_classes=num_classes).to(device)
        elif model_name == 'resnet50':
            return resnet50(num_classes=num_classes).to(device)
        elif model_name == 'vgg11':
            return vgg(num_classes=num_classes, model_name="vgg11").to(device)
        elif model_name == 'vgg13':
            return vgg(num_classes=num_classes, model_name="vgg13").to(device)
        elif model_name == 'vgg16':
            return vgg(num_classes=num_classes, model_name="vgg16").to(device)
        elif model_name == 'vgg19':
            return vgg(num_classes=num_classes, model_name="vgg19").to(device)
        elif model_name == 'densenet121':
            return densenet121(num_classes=num_classes).to(device)
        elif model_name == 'densenet169':
            return densenet169(num_classes=num_classes).to(device)
        elif model_name == 'densenet201':
            return densenet201(num_classes=num_classes).to(device)
        elif model_name == 'densenet161':
            return densenet161(num_classes=num_classes).to(device)
        elif model_name == 'vit16':
            return ViTForImageClassification.from_pretrained(
                '/home/sharing/disk2/zhangxiaohan/constitution/code/vit-base-patch16-224',
                num_labels=num_classes,
                ignore_mismatched_sizes=True
            ).to(device)
        elif model_name == 'vit16_0725':
            return vit_base_patch16_224(num_classes=num_classes).to(device)
        elif model_name == 'vit1621k_0725':
            return vit_base_patch16_224_in21k(num_classes=num_classes).to(device)
        else:
            raise ValueError(f"Unsupported model: {model_name}")

    # 创建模型
    model = create_model(args.model, args.cn, device)

    optimizer = Adam(params=model.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))  # 修复beta2参数错误（原代码写的beta1）
    loss_fn = CrossEntropyLoss()
    train_table = PrettyTable(['theme', 'resize', 'batch size', 'epoch', 'learning rate', 'beta1', 'beta2', 'directory of log'],
                              min_table_width=180)
    train_table.add_row([args.cl, args.rs, args.bs, args.e, args.lr, args.beta1, args.beta2, args.ld])
    file_logger.info('Train information:\n{}\n'.format(train_table))
# ----------------------------------------------------------------------------------------------------------------------
    # 开始训练
    file_logger.info("Train begins......")
    losses = []
    accuracies = []
    precisions = []
    recalls = []
    f1s = []
    # 【修改1：移除 best_checkpoint 和 best_model_full 相关变量（无需保存最佳模型）】
    shapeuse = 0
    preduse = 0
    labeluse = 0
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
            x_train, y_train = train_data
            shapeuse = x_train.shape
            x_train = x_train.to(device)
            y_train = y_train.to(device)
            
            # 处理ViT模型的输出（logits）
            if args.model.startswith('vit'):
                output = model(x_train).logits
            else:
                output = model(x_train)
            
            loss = loss_fn(output, y_train)
            optimizer.zero_grad()
            train_loss += loss.clone().detach().cpu().numpy()
            loss.backward()
            optimizer.step()
            train_bar.set_description("Epoch:{}/{} Step:{}/{}".format(epoch + 1, args.e, i + 1, len(train_dl)))
            train_bar.set_postfix({"train loss": "%.3f" % loss.data})
            i += 1
        train_loss = train_loss / i if i > 0 else 0.  # 避免除0
        file_logger.info("Epoch {} loss: {:.4f}".format(epoch + 1, train_loss))
        losses.append(train_loss)

        model.eval()  # 等价于model.train(False)
        valid_bar = tqdm(iter(valid_dl), ncols=150, colour='blue')
        valid_acc = 0.
        valid_pre = 0.
        valid_recall = 0.
        valid_f1 = 0.
        i = 0
        with torch.no_grad():  # 验证阶段禁用梯度计算，节省内存
            for valid_data in valid_bar:
                x_valid, y_valid = valid_data
                x_valid = x_valid.to(device)
                y_valid_ = y_valid.clone().detach().numpy().tolist()
                
                # 处理ViT模型的输出
                if args.model.startswith('vit'):
                    output = model(x_valid).logits
                else:
                    output = model(x_valid)
                
                output_ = output.clone().detach().cpu()
                _, pred = torch.max(output_, 1)
                pred_ = pred.clone().detach().numpy().tolist()
                output_ = output_.numpy().tolist()
                valid_bar.set_description("Epoch:{}/{} Step:{}/{}".format(epoch + 1, args.e, i + 1, len(valid_dl)))
                prediction.extend(pred_)
                label.extend(y_valid_)
                score.extend(output_)
                i += 1

        # 计算验证集指标（添加zero_division避免报错）
        if len(label) > 0 and len(prediction) > 0:
            valid_acc = accuracy_score(y_true=label, y_pred=prediction)
            valid_pre = precision_score(y_true=label, y_pred=prediction, average='weighted', zero_division=0)
            valid_recall = recall_score(y_true=label, y_pred=prediction, average='weighted', zero_division=0)
            valid_f1 = f1_score(y_true=label, y_pred=prediction, average='weighted', zero_division=0)
        else:
            valid_acc = valid_pre = valid_recall = valid_f1 = 0.
        
        preduse = prediction
        labeluse = label
        # 验证阶段信息输出
        indicator_table = PrettyTable(['Accuracy', 'Precision', 'Recall', 'F1'])
        indicator_table.add_row([round(valid_acc, 4), round(valid_pre, 4), round(valid_recall, 4), round(valid_f1, 4)])
        file_logger.info('\nValidation Indicators:\n{}\n'.format(indicator_table))
        # 保存指标
        accuracies.append(valid_acc)
        precisions.append(valid_pre)
        recalls.append(valid_recall)
        f1s.append(valid_f1)
        
        # 【修改2：完全删除每个epoch的checkpoint保存逻辑（包括checkpoint_dir_temp相关代码）】

    et = datetime.now()
    train_time = (et - st).total_seconds() / 60  # 训练时间（分钟）
    file_logger.info("Training finished! Total time: {:.2f} minutes".format(train_time))
    file_logger.info("optimizer:\n{}\nmodel:\n{}\n".format(optimizer, model))
# ----------------------------------------------------------------------------------------------------------------------
    # 后续工作：生成报告、绘图（移除所有模型权重保存逻辑）
    # 生成指标DataFrame
    df = df_generator(args.e, [losses, accuracies, precisions, recalls, f1s], os.path.join(log_dir, 'indicators.csv'))
    
    # 【修改3：完全删除权重保存逻辑（包括checkpoint_dir创建、last_weight、best_f1相关保存）】

    # 绘图（保留必要的图表，不占太多空间）
    log_plot(df, log_dir)
    dataset_distribution(args.csvp, classes, args.cl, log_dir)
    # generate_feature('201509070028.jpg', args.rs, os.path.join(checkpoint_dir, 'best_f1.pth'), os.path.join(log_dir, 'feature_maps'))  # 注释：需要模型权重，已移除
    get_confusion_matrix(y_pred=preduse, y_label=labeluse, cls_num=args.cn, fig_save_dir=log_dir)
# -----------------------------------------------------------------------TEST-----------------------------------------------
    file_logger.info("Start testing with final model......")
    # 【修改4：测试阶段直接使用训练后的最终模型（不再加载best_f1模型，因为未保存）】
    test_model = model.eval()  # 直接使用当前训练好的模型

    test_prediction = []
    test_label = []
    test_score = []

    with torch.no_grad():  # 测试阶段禁用梯度计算
        test_bar = tqdm(iter(test_dl), ncols=150, colour='green')
        for test_data in test_bar:
            x_test, y_test = test_data  # DataLoader返回批量数据，形状为(batch_size, C, H, W)（4维）
            x_test = x_test.to(device)
            y_test_ = y_test.clone().detach().numpy().tolist()
            
            # 处理ViT模型的输出
            if args.model.startswith('vit'):
                output = test_model(x_test).logits
            else:
                output = test_model(x_test)
            
            output_ = output.clone().detach().cpu()
            _, pred = torch.max(output_, 1)
            pred_ = pred.clone().detach().numpy().tolist()
            output_ = output_.numpy().tolist()
            
            test_prediction.extend(pred_)
            test_label.extend(y_test_)
            test_score.extend(output_)

    # 计算测试集指标
    if len(test_label) > 0 and len(test_prediction) > 0:
        test_acc = accuracy_score(y_true=test_label, y_pred=test_prediction)
        test_pre = precision_score(y_true=test_label, y_pred=test_prediction, average='weighted', zero_division=0)
        test_recall = recall_score(y_true=test_label, y_pred=test_prediction, average='weighted', zero_division=0)
        test_f1 = f1_score(y_true=test_label, y_pred=test_prediction, average='weighted', zero_division=0)
        test_reports = classification_report(test_label, test_prediction, digits=4, zero_division=0)
        test_confusion = confusion_matrix(test_label, test_prediction)
    else:
        test_acc = test_pre = test_recall = test_f1 = 0.
        test_reports = "No test data or prediction results"
        test_confusion = "No confusion matrix available"

    # 测试阶段信息输出
    test_indicator_table = PrettyTable(['Accuracy', 'Precision', 'Recall', 'F1'])
    test_indicator_table.add_row([round(test_acc, 4), round(test_pre, 4), round(test_recall, 4), round(test_f1, 4)])
    file_logger.info("TEST RESULTS (using final model)")
    file_logger.info('\nTest Indicators:\n{}\n'.format(test_indicator_table))
    file_logger.info('\nClassification Report:\n{}\n'.format(test_reports))
    file_logger.info('\nConfusion Matrix:\n{}\n'.format(test_confusion))

    # 保存测试结果
    test_result_path = os.path.join(log_dir, 'test_results.txt')
    with open(test_result_path, 'w') as f:
        f.write("Test Indicators:\n{}\n".format(test_indicator_table))
        f.write("\nClassification Report:\n{}\n".format(test_reports))
        f.write("\nConfusion Matrix:\n{}\n".format(test_confusion))
    file_logger.info("Test results saved to: {}".format(test_result_path))