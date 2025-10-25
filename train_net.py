import logging
import os
import time
from collections import OrderedDict
from functools import partial

import torch
from detectron2.checkpoint import DetectionCheckpointer, PeriodicCheckpointer
from detectron2.config import get_cfg
from detectron2.data import (
    DatasetMapper,
    MetadataCatalog,
    build_detection_test_loader,
    build_detection_train_loader,
)
from detectron2.engine import (
    default_argument_parser,
    default_setup,
    default_writers,
    launch,
)
from detectron2.evaluation import (
    DatasetEvaluators,
    SemSegEvaluator,
    print_csv_format,
)
from detectron2.modeling import SemanticSegmentor, build_model
from detectron2.solver import build_optimizer
from detectron2.utils.events import EventStorage
from Errome import ERM

import net
from utils.argument_parser import argument_parser
from utils.dataset import get_dataset_txt_config, register_dataset
from utils.evaluator import (
    MySemSegEvaluator,
    inference_on_dataset,
    inference_on_dataset_patch,
)
from utils.lr_scheduler import build_lr_scheduler
from utils.transform import (
    get_test_transforms,
    get_training_transforms,
)
from utils.utils import get_time

logger = logging.getLogger("detectron2")

# import torch._dynamo

# torch._dynamo.config.suppress_errors = True


def get_evaluator(cfg, dataset_name, output_folder=None):
    """
    Create evaluator(s) for a given dataset.
    This uses the special metadata "evaluator_type" associated with each builtin dataset.
    For your own dataset, you can simply create an evaluator manually in your
    script and do not have to worry about the hacky if-else logic here.
    """
    if output_folder is None:
        output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
    evaluator_list = []
    evaluator_type = MetadataCatalog.get(dataset_name).evaluator_type
    if evaluator_type in ["sem_seg", "coco_panoptic_seg"]:
        evaluator_list.append(
            MySemSegEvaluator(
                dataset_name,
                distributed=False,
                output_dir=output_folder,
            )
        )
    if len(evaluator_list) == 0:
        raise NotImplementedError(
            "no Evaluator for the dataset {} with the type {}".format(
                dataset_name, evaluator_type
            )
        )
    if len(evaluator_list) == 1:
        return evaluator_list[0]
    return DatasetEvaluators(evaluator_list)


def do_test(cfg, model):
    results = OrderedDict()
    inferencer = (
        partial(
            inference_on_dataset_patch,
            patch_size=cfg.INPUT.PATCH_SIZE,
            num_classes=cfg.MODEL.BACKBONE.NUM_CLASSES,
        )
        if ("INFERENCE_MODE" in cfg.INPUT and cfg.INPUT.INFERENCE_MODE == "patch")
        else inference_on_dataset
    )
    for dataset_name in cfg.DATASETS.TEST:
        logger.info(f"Start inference on {dataset_name}")
        mapper = DatasetMapper(
            cfg, is_train=False, augmentations=get_test_transforms(cfg)
        )
        data_loader = build_detection_test_loader(cfg, dataset_name, mapper=mapper)
        evaluator = get_evaluator(
            cfg, dataset_name, os.path.join(cfg.OUTPUT_DIR, "inference", dataset_name)
        )

        results_i = inferencer(model, data_loader, evaluator)
        results[dataset_name] = results_i
        logger.info("Evaluation results for {} in csv format:".format(dataset_name))
        print_csv_format(results_i)
    if len(results) == 1:
        results = list(results.values())[0]
    return results


def do_train(cfg, model, resume=False):
    model.train()
    optimizer = build_optimizer(cfg, model)
    scheduler = build_lr_scheduler(cfg, optimizer)

    checkpointer = DetectionCheckpointer(
        model, cfg.OUTPUT_DIR, optimizer=optimizer, scheduler=scheduler
    )
    start_iter = (
        checkpointer.resume_or_load(cfg.MODEL.WEIGHTS, resume=resume).get(
            "iteration", -1
        )
        + 1
    )
    max_iter = cfg.SOLVER.MAX_ITER

    periodic_checkpointer = PeriodicCheckpointer(
        checkpointer, cfg.SOLVER.CHECKPOINT_PERIOD, max_iter=max_iter
    )

    writers = default_writers(cfg.OUTPUT_DIR, max_iter)

    # compared to "train_net.py", we do not support accurate timing and
    # precise BN here, because they are not trivial to implement in a small training loop
    mapper = DatasetMapper(
        cfg, is_train=True, augmentations=get_training_transforms(cfg)
    )
    data_loader = build_detection_train_loader(cfg, mapper=mapper)
    logger.info("Starting training from iteration {}".format(start_iter))
    with EventStorage(start_iter) as storage:
        storage.device = cfg.MODEL.DEVICE
        for data, iteration in zip(data_loader, range(start_iter, max_iter)):
            storage.iter = iteration
            start_time = time.perf_counter()
            loss_dict = model(data)

            losses = sum(loss_dict.values())
            # logger.info(f"iteration {iteration} lr {losses}")
            assert torch.isfinite(losses).all(), loss_dict

            # 记录损失
            loss_dict_digit = {k: v.item() for k, v in loss_dict.items()}
            total_loss = sum(loss for loss in loss_dict_digit.values())
            storage.put_scalars(total_loss=total_loss, **loss_dict_digit)

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            # 记录学习率
            # defaults: {'lr': 0.01, 'momentum': 0.9, 'dampening': 0, 'weight_decay': 0.0001, 'nesterov': False, 'maximize': False, 'foreach': True, 'differentiable': False}
            # param_group: [{'lr': 1e-05, 'params': [...], 'momentum': 0.9, 'dampening': 0, 'weight_decay': 0.0001, 'nesterov': False, 'maximize': False, 'foreach': True, 'differentiable': False, 'initial_lr': 0.01},
            #               {'lr': 1e-05, 'weight_decay': 0.0, 'params': [...], 'momentum': 0.9, 'dampening': 0, 'nesterov': False, 'maximize': False, 'foreach': True, 'differentiable': False, 'initial_lr': 0.01}]
            lr = optimizer.param_groups[0]["lr"]
            storage.put_scalar("lr", lr, smoothing_hint=False)

            scheduler.step()
            end_time = time.perf_counter()
            loss_dict_str = {
                "iter": iteration,
                "time": f"{(end_time - start_time):.4f} s",
                **{k: f"{v.item():.4f}" for k, v in loss_dict.items()},
                "lr": f"{lr:.2e}",
            }
            logger.info(
                "  ".join([f"{key}: {value}" for key, value in loss_dict_str.items()])
            )

            if (
                cfg.TEST.EVAL_PERIOD > 0
                and (iteration + 1) % cfg.TEST.EVAL_PERIOD == 0
                and iteration != max_iter - 1
            ):
                do_test(cfg, model)
                # Compared to "train_net.py", the test results are not dumped to EventStorage

            if iteration - start_iter > 5 and (
                (iteration + 1) % 20 == 0 or iteration == max_iter - 1
            ):
                for writer in writers:
                    writer.write()
            periodic_checkpointer.step(iteration)


def add_config(cfg, args):
    output_dir = cfg.OUTPUT_DIR
    output_dir = output_dir.replace("\\", "/")
    if output_dir != "./":  # 当前输出目录不是当前目录时，则加上时间
        if output_dir[-1] == "/":
            output_dir = output_dir[:-1]
        output_dir = output_dir + "_" + get_time(mode=1)
        cfg.OUTPUT_DIR = output_dir

    # 数据集
    if args.dataset:
        cfg.DATASETS.NAME = args.dataset

    # 设备
    if args.device:
        if args.device == "cpu":
            cfg.MODEL.DEVICE = "cpu"
        else:
            cfg.MODEL.DEVICE = f"cuda:{args.device}"

    # 参数
    if args.weight:
        cfg.MODEL.WEIGHTS = args.weight


def setup(args):
    """
    Create configs and perform basic setups.
    """
    cfg = get_cfg()
    cfg.set_new_allowed(True)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    add_config(cfg, args)
    cfg.freeze()
    default_setup(
        cfg, args
    )  # if you don't like any of the default setup, write your own setup code
    return cfg


def main(args):
    cfg = setup(args)
    dataset_name = cfg.DATASETS.NAME
    dataset_train = cfg.DATASETS.TRAIN[0]
    dataset_test = cfg.DATASETS.TEST[0]

    dataset_train_txt, dataset_test_txt, dataset_config = get_dataset_txt_config(
        dataset_name, dataset_train, dataset_test
    )
    register_dataset(dataset_train, dataset_train_txt, **dataset_config)
    register_dataset(dataset_test, dataset_test_txt, test=True, **dataset_config)
    model = build_model(cfg)
    # model = torch.compile(model)
    logger.info("Model:\n{}".format(model))
    if args.eval_only:
        DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
            cfg.MODEL.WEIGHTS, resume=args.resume
        )
        return do_test(cfg, model)

    do_train(cfg, model, resume=args.resume)
    return do_test(cfg, model)


args = argument_parser().parse_args()
# args.config_file = (
#     "/media/data/hc/code/my_unet/configs/glasses/BASeg-DS64-Semantic.yaml"
# )
# args.config_file = (
#     "/media/data/hc/code/my_unet/configs/glasses/EdgeInform-UNet-DS64-Semantic.yaml"
# )
if not args.config_file:
    args.config_file = (
        # "/media/data/hc/code/my_unet/configs/isic_2017/VMamba-UNet-DS32-Semantic.yaml"
        # "/media/data/hc/code/my_unet/configs/glasses/EVMamba-EIv3-SAUv4-UNet-DS32-Semantic.yaml"
        # "/media/data/hc/code/my_unet/configs/glasses/SAUpsample-UNet-DS64-Semantic.yaml"
        # "/media/data/hc/code/my_unet/configs/isic_2018/DyS-UNet-DS64-Semantic.yaml"
        "/media/data/hc/code/my_unet/configs/glasses/EdgeInform-UNet-DS64-Semantic.yaml"
        # "/media/data/hc/code/my_unet/configs/glasses/Base-UNet-DS64-Semantic.yaml"
    )


@ERM.notify(
    recever="xx@163.com",
    message=f"数据集：{args.config_file.split('/')[-2]}，训练配置：{args.config_file.split('/')[-1]}",
)
def invoke_main() -> None:
    # if not args.config_file:
    #     args.config_file = config_file
    # args.device = "0"
    # # if
    # args.config_file = (
    #     "/media/data/hc/code/my_unet/configs/isic_2017/SAU-UNet-DS64-Semantic.yaml"
    # )
    # args.weight = "/media/data/hc/code/my_unet/results_spec/isic2017_ds64/results_ISIC_DyS/model_final.pth"
    # args.config_file = "/media/data/hc/code/my_unet/results_spec/isic2018_ds64/results_sauv4/config.yaml"
    # args.config_file = (
    #     "/media/data/hc/code/my_unet/configs/glasses/EdgeInform-UNet-DS64-Semantic.yaml"
    # )
    # args.weight = "/media/data/hc/code/my_unet/results_spec/isic2018_ds64/results_sauv4/model_0239999.pth"
    # args.resume = True
    # args.eval_only = True

    print("Command Line Args:", args)
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )


if __name__ == "__main__":
    invoke_main()  # pragma: no cover
