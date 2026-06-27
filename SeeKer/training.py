import os
import shutil
import torch
from tqdm import tqdm
import math
from validation import score_anomalies


class SeeKerTrainer:
    def __init__(self, args, model, train_loader, test_loader, val_loader, val_metadata, test_metadata,
                 optimizer_f=None, log_writer=None, dataset="UBnormal"):
        self.model = model
        self.args = args
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.val_metadata = val_metadata
        self.test_metadata = test_metadata
        self.test_loader = test_loader
        self.log_writer = log_writer
        self.optimizer = optimizer_f(self.model.parameters())
        self.dataset = dataset

    def gen_checkpoint_state(self, epoch):
        checkpoint_state = {'epoch': epoch + 1,
                            'state_dict': self.model.state_dict(),
                            'optimizer': self.optimizer.state_dict(), }
        return checkpoint_state

    def save_checkpoint(self, epoch, is_best=False, filename=None):
        state = self.gen_checkpoint_state(epoch)
        if filename is None:
            filename = f'checkpoint_{epoch}.pth'

        state['args'] = self.args

        path_join = os.path.join(self.args.ckpt_dir, filename)
        torch.save(state, path_join)
        if is_best:
            shutil.copy(path_join, os.path.join(self.args.ckpt_dir, 'checkpoint_best.pth.tar'))

    def load_checkpoint(self, filename):
        filename = filename
        try:
            checkpoint = torch.load(filename, map_location=self.args.device, weights_only=False)
            self.start_epoch = checkpoint['epoch']
            self.model.load_state_dict(checkpoint['state_dict'], strict=False)
            # self.model.set_actnorm_init()
            self.optimizer.load_state_dict(checkpoint['optimizer'])
            print("Checkpoint loaded successfully from '{}' at (epoch {})\n"
                  .format(filename, checkpoint['epoch']))
        except FileNotFoundError:
            print("No checkpoint exists from '{}'. Skipping...\n".format(self.args.ckpt_dir))

    

    def _gaussian_lnp(self, x_tgt, mu, logvar):
        logvar = torch.clamp(logvar, min=-10.0, max=10.0)
        var = torch.exp(logvar)
        e_inv = torch.diag_embed(1. / var)
        return -0.5 * (
            torch.einsum('bti,btij,btj->bt', x_tgt - mu, e_inv, x_tgt - mu)
            + torch.sum(logvar, dim=-1) + x_tgt.shape[-1] * math.log(math.pi * 2))

    def joint_lnp(self, x):
        B, T, N, A = x.shape
        out = self.model(x)

        mu, logvar = torch.chunk(out, 2, dim=1)
        mu = mu.reshape(B, T * N, A)[:, (-N - 1):-1]
        logvar = logvar.reshape(B, T * N, A)[:, (-N - 1):-1]

        x_tgt = x.reshape(B, T * N, A)[:, -N:]
        return self._gaussian_lnp(x_tgt, mu, logvar)

    def joint_lnp_full_window(self, x):
        """Per-keypoint log-density for frames 1..T-1 in each sliding window."""
        B, T, N, A = x.shape
        out = self.model(x)

        mu, logvar = torch.chunk(out, 2, dim=1)
        mu = mu.reshape(B, T * N, A)
        logvar = logvar.reshape(B, T * N, A)
        x_flat = x.reshape(B, T * N, A)

        x_tgt = x_flat[:, N:]
        mu = mu[:, N:]
        logvar = logvar[:, N:]
        frame_lnp = self._gaussian_lnp(x_tgt, mu, logvar)

        pad = torch.zeros(B, N, device=x.device, dtype=x.dtype)
        return torch.cat([pad, frame_lnp], dim=1)
    


    def train(self, clip=100):
        start_epoch = 0
        num_epochs = self.args.epochs
        self.model.train()
        self.model = self.model.to(self.args.device)
        all_val_auc = {}
        for epoch in range(start_epoch, num_epochs):
            self.model.train()

            print("Starting Epoch {} / {}".format(epoch + 1, num_epochs))
            pbar = tqdm(self.train_loader)
            for _, data_arr in enumerate(pbar):
                x = torch.permute(data_arr[0], (0,2,3,1))[..., :2]
                x = x.to(self.args.device, non_blocking=True) 
                
                lnp = self.joint_lnp(x.float())

                negloglik_loss = - lnp.sum(-1).mean() 
                negloglik_loss.backward()
                
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip)
                self.optimizer.step()
                self.optimizer.zero_grad()

                pbar.set_description("Loss: {}".format(negloglik_loss.item()))

            self.log_writer.add_scalar('NLL Loss', negloglik_loss.item(), epoch )

            if self.dataset not in ["ShanghaiTech", "ShanghaiTech-HR", "MSAD"]:
                auc_val = self.validate()
                all_val_auc[epoch] = auc_val
            else:
                auc_val = 0

            is_best = auc_val == max(all_val_auc.values(), default=0)
            if is_best:
                self.save_checkpoint(epoch=epoch, filename="checkpoint_best.pth")
            if (epoch + 1) % 25 == 0 or epoch + 1 == num_epochs:
                self.save_checkpoint(epoch=epoch, filename=f"checkpoint_epoch_{epoch + 1}.pth")

        return auc_val
    
    def validate(self):
        self.model.eval()
        self.model.to(self.args.device)
        pbar = tqdm(self.val_loader)
        probs = torch.empty(0).to(self.args.device)
        print("Starting Eval")
        for _, data_arr in enumerate(pbar):

            x = torch.permute(data_arr[0], (0,2,3,1))[..., :2]
            x = x.to(self.args.device, non_blocking=True) 

            conf = torch.permute(data_arr[0], (0,2,3,1))[..., -1]
            B, T, N, _ = x.shape    

            with torch.no_grad():
                lnp =  self.joint_lnp(x.float())

                pad = torch.randn(B, (T-1)*N).to(self.args.device)
                nll = - torch.cat((pad, lnp), dim=1)
                nll = nll.view(B, T, N) * conf.to(self.args.device)
                nll = nll.flatten(start_dim=1)
            
            probs = torch.cat((probs, nll), dim=0) # nll is the anomaly score
        anomaly_scores_kp = probs.cpu().detach().numpy().squeeze().copy(order='C')

        auc = score_anomalies(anomaly_scores_kp, self.val_metadata, args=self.args, split='validation')

        print("AUC on val:", auc)
        return auc  
    
    
    def test(self, ret_all=False, sigma=0, conf_weighting=True):
        self.model.eval()
        self.model.to(self.args.device)
        pbar = tqdm(self.test_loader)
        probs = torch.empty(0).to(self.args.device)
        print("Starting Test")
        for itern, data_arr in enumerate(pbar):

            x = torch.permute(data_arr[0], (0,2,3,1))[..., :2]
            x = x.to(self.args.device, non_blocking=True) 

            conf = torch.permute(data_arr[0], (0,2,3,1))[..., -1]
            if not conf_weighting:
                conf = torch.ones_like(conf)
            B, T, N, _ = x.shape    

            with torch.no_grad():
                lnp = self.joint_lnp(x.float())
                pad = torch.randn(B, (T - 1) * N, device=self.args.device)
                nll = -torch.cat((pad, lnp), dim=1)
                nll = nll.view(B, T, N) * conf.to(self.args.device)
                nll = nll.flatten(start_dim=1)

            probs = torch.cat((probs, nll), dim=0) # nll is the anomaly score
        anomaly_scores_kp = probs.cpu().detach().numpy().squeeze().copy(order='C')

        auc = score_anomalies(
            anomaly_scores_kp, self.test_metadata, args=self.args, split='test', sigma=sigma)

        print("AUC on test forward:", auc)
        if ret_all:
            _, scores_np, gt_np = score_anomalies(
                anomaly_scores_kp, self.test_metadata, args=self.args, split='test',
                sigma=sigma, ret_gt=True)
            return auc, scores_np, gt_np
        return auc
        

    


    






