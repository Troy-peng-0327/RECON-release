'''
by lyuwenyu
'''
import time 
import json
import datetime

import torch 

from src.misc import dist
from src.data import get_coco_api_from_dataset

from .solver import BaseSolver
from .det_engine import train_one_epoch, evaluate


class DetSolver(BaseSolver):

    def _safit_eval_args(self):
        """Decide whether per-epoch eval uses SAFit area bins instead of COCO IoU mAP.
        Dataset-scoped: ON for RGBT-Tiny (detected from the val ann_file path), OFF for
        everything else. A config key `use_safit_eval: true|false` overrides the auto-detect;
        `safit_max_dets` (default [10,100,300]) sets the maxDets triple."""
        ann = str(getattr(self.val_dataloader.dataset, 'ann_file', '') or '')
        use_safit = self.cfg.yaml_cfg.get('use_safit_eval', None)
        if use_safit is None:
            use_safit = 'RGBT-Tiny' in ann
        max_dets = self.cfg.yaml_cfg.get('safit_max_dets', [10, 100, 300])
        if use_safit:
            print(f'[eval] SAFit metric ENABLED (bins all/tiny/extreme small/small/medium/large, '
                  f'maxDets={max_dets}); best.pth tracks SAFit-all AP. ann_file={ann}')
        return bool(use_safit), max_dets

    def fit(self, ):
        print("Start training")
        self.train()

        args = self.cfg 
        
        n_parameters = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print('number of params:', n_parameters)

        base_ds = get_coco_api_from_dataset(self.val_dataloader.dataset)
        use_safit, safit_max_dets = self._safit_eval_args()
        # best_stat = {'coco_eval_bbox': 0, 'coco_eval_masks': 0, 'epoch': -1, }
        best_stat = {'epoch': -1, }
        best_ap = -1.0   # disk saver: keep only best.pth + checkpoint.pth (last)

        start_time = time.time()
        for epoch in range(self.last_epoch + 1, args.epoches):
            if dist.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)
            
            train_stats = train_one_epoch(
                self.model, self.criterion, self.train_dataloader, self.optimizer, self.device, epoch,
                args.clip_max_norm, print_freq=args.log_step, ema=self.ema, scaler=self.scaler)

            self.lr_scheduler.step()
            
            if self.output_dir:
                # keep ONLY a rolling latest checkpoint here (resume-safe, pre-eval);
                # best.pth is saved after eval below. No per-epoch checkpointNNNN.pth
                # files -> a run uses ~2.4GB instead of ~16GB and won't fill the disk.
                dist.save_on_master(self.state_dict(epoch), self.output_dir / 'checkpoint.pth')

            module = self.ema.module if self.ema else self.model
            test_stats, coco_evaluator = evaluate(
                module, self.criterion, self.postprocessor, self.val_dataloader, base_ds, self.device, self.output_dir,
                use_safit=use_safit, safit_max_dets=safit_max_dets
            )

            # TODO 
            for k in test_stats.keys():
                if k in best_stat:
                    best_stat['epoch'] = epoch if test_stats[k][0] > best_stat[k] else best_stat['epoch']
                    best_stat[k] = max(best_stat[k], test_stats[k][0])
                else:
                    best_stat['epoch'] = epoch
                    best_stat[k] = test_stats[k][0]
            print('best_stat: ', best_stat)

            # save best.pth only when COCO AP improves (disk saver: best + last only)
            if self.output_dir:
                _ap = test_stats.get('coco_eval_bbox', [-1.0])[0]
                if _ap > best_ap:
                    best_ap = _ap
                    dist.save_on_master(self.state_dict(epoch), self.output_dir / 'best.pth')


            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                        **{f'test_{k}': v for k, v in test_stats.items()},
                        'epoch': epoch,
                        'n_parameters': n_parameters}

            if self.output_dir and dist.is_main_process():
                with (self.output_dir / "log.txt").open("a") as f:
                    f.write(json.dumps(log_stats) + "\n")

                # for evaluation logs
                if coco_evaluator is not None:
                    (self.output_dir / 'eval').mkdir(exist_ok=True)
                    if "bbox" in coco_evaluator.coco_eval:
                        filenames = ['latest.pth']
                        if epoch % 50 == 0:
                            filenames.append(f'{epoch:03}.pth')
                        for name in filenames:
                            torch.save(coco_evaluator.coco_eval["bbox"].eval,
                                    self.output_dir / "eval" / name)

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('Training time {}'.format(total_time_str))


    def val(self, ):
        self.eval()

        base_ds = get_coco_api_from_dataset(self.val_dataloader.dataset)
        use_safit, safit_max_dets = self._safit_eval_args()

        module = self.ema.module if self.ema else self.model
        test_stats, coco_evaluator = evaluate(module, self.criterion, self.postprocessor,
                self.val_dataloader, base_ds, self.device, self.output_dir,
                use_safit=use_safit, safit_max_dets=safit_max_dets)
                
        if self.output_dir:
            dist.save_on_master(coco_evaluator.coco_eval["bbox"].eval, self.output_dir / "eval.pth")
        
        return
