"""Networks for the SUNetGAN re-implementation.

The baseline modules (ResnetGenerator, NLayerDiscriminator, init_weights,
GANLoss, ImagePool) follow the official CycleGAN PyTorch release
(https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix, BSD licence) with its
default CycleGAN settings. The SUNetGAN generator and the spectrally normalized
discriminator follow Tables 1 and 2 of the manuscript.

Generators (ablation variants of Table 3):
  resnet9        CycleGAN ResNet generator, 9 blocks, instance norm   (CycleGAN, netD_A)
  unet256        official CycleGAN/pix2pix U-Net, 8 downsamplings     (netG_A: U-Net only)
  sunet_plain    SUNet skeleton, plain ResNet blocks, no SA, no SN    (netG_B: ResNet + U-Net)
  sunet_sa       SUNet skeleton with SP_SEA blocks, no SN             (netG_C: ResNet + U-Net + SA)
  resnet9_sa     ResNet generator whose 9 blocks have the SA path     (netG_D: ResNet + SA)
  sunet_sn_part  sunet_sa with SN in the transformation blocks only   (netG_E: partial SN, ASSUMED)
  sunet          SUNetGAN generator of Table 1, "full SN"             (netG_F)
Discriminators:
  basic          70x70 PatchGAN, instance norm (CycleGAN default)
  sn             PatchGAN with SN on all five convs, no norm (Table 2, netD_A)

Variant definitions marked ASSUMED, and the block counts of netG_B/C/D, are
our reading of the manuscript and must be confirmed (SPEC section 9).
"""
import functools
import random

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


# --------------------------------------------------------------------------
# Initialisation and helpers (as in the official CycleGAN code)
# --------------------------------------------------------------------------
def init_weights(net, gain=0.02):
    """Normal(0, 0.02) init for conv/linear weights, Normal(1, 0.02) for BN."""
    def init_func(m):
        classname = m.__class__.__name__
        if hasattr(m, "weight") and ("Conv" in classname or "Linear" in classname):
            # Spectrally normalized layers keep the raw weight in weight_orig.
            w = m.weight_orig if hasattr(m, "weight_orig") else m.weight
            nn.init.normal_(w.data, 0.0, gain)
            if getattr(m, "bias", None) is not None:
                nn.init.constant_(m.bias.data, 0.0)
        elif "BatchNorm2d" in classname:
            nn.init.normal_(m.weight.data, 1.0, gain)
            nn.init.constant_(m.bias.data, 0.0)
    net.apply(init_func)
    return net


class GANLoss(nn.Module):
    """'vanilla' = binary cross-entropy (Eq. 1 of the manuscript); 'lsgan' = least squares."""

    def __init__(self, gan_mode="vanilla"):
        super().__init__()
        if gan_mode == "vanilla":
            self.loss = nn.BCEWithLogitsLoss()
        elif gan_mode == "lsgan":
            self.loss = nn.MSELoss()
        else:
            raise ValueError(gan_mode)

    def forward(self, prediction, target_is_real):
        target = torch.ones_like(prediction) if target_is_real else torch.zeros_like(prediction)
        return self.loss(prediction, target)


class ImagePool:
    """History buffer of 50 generated images (Shrivastava et al.), as in CycleGAN."""

    def __init__(self, pool_size=50):
        self.pool_size = pool_size
        self.images = []

    def state(self):
        """Pool contents on CPU, for checkpoints."""
        return [im.detach().cpu() for im in self.images]

    def load_state(self, images):
        """Restore the pool; images are moved to the right device on the next query."""
        self.images = list(images)

    def query(self, images):
        if self.pool_size == 0:
            return images
        if self.images and self.images[0].device != images.device:
            self.images = [im.to(images.device) for im in self.images]
        out = []
        for image in images:
            image = image.detach().unsqueeze(0)
            if len(self.images) < self.pool_size:
                self.images.append(image)
                out.append(image)
            elif random.uniform(0, 1) > 0.5:
                idx = random.randint(0, self.pool_size - 1)
                old = self.images[idx].clone()
                self.images[idx] = image
                out.append(old)
            else:
                out.append(image)
        return torch.cat(out, 0)


# --------------------------------------------------------------------------
# Baseline CycleGAN generator and discriminator
# --------------------------------------------------------------------------
class ResnetBlock(nn.Module):
    def __init__(self, dim, norm_layer, use_dropout):
        super().__init__()
        layers = [nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3, bias=True), norm_layer(dim), nn.ReLU(True)]
        if use_dropout:
            layers.append(nn.Dropout(0.5))
        layers += [nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3, bias=True), norm_layer(dim)]
        self.conv_block = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.conv_block(x)


class ResnetGenerator(nn.Module):
    """CycleGAN 'resnet_9blocks' generator (instance norm, no dropout).

    With use_sa=True every block also has the self-attention path of the
    SP_SEA block (no SN), which gives the netG_D variant (ResNet + SA).
    """

    def __init__(self, input_nc=3, output_nc=3, ngf=64, n_blocks=9, use_dropout=False, use_sa=False):
        super().__init__()
        norm_layer = functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
        model = [nn.ReflectionPad2d(3), nn.Conv2d(input_nc, ngf, 7, bias=True), norm_layer(ngf), nn.ReLU(True)]
        for i in range(2):
            mult = 2 ** i
            model += [nn.Conv2d(ngf * mult, ngf * mult * 2, 3, stride=2, padding=1, bias=True),
                      norm_layer(ngf * mult * 2), nn.ReLU(True)]
        mult = 4
        for _ in range(n_blocks):
            if use_sa:
                model.append(SPSEAResnetBlock(ngf * mult, norm_layer, use_dropout, sn=False))
            else:
                model.append(ResnetBlock(ngf * mult, norm_layer, use_dropout))
        for i in range(2):
            mult = 2 ** (2 - i)
            model += [nn.ConvTranspose2d(ngf * mult, ngf * mult // 2, 3, stride=2, padding=1, output_padding=1, bias=True),
                      norm_layer(ngf * mult // 2), nn.ReLU(True)]
        model += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, output_nc, 7), nn.Tanh()]
        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)


class NLayerDiscriminator(nn.Module):
    """70x70 PatchGAN. With sn=True: SN on every conv and no norm layers (Table 2, netD_A)."""

    def __init__(self, input_nc=3, ndf=64, n_layers=3, sn=False):
        super().__init__()
        wrap = spectral_norm if sn else (lambda m: m)
        norm = (lambda c: nn.Identity()) if sn else \
            functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
        bias = True  # instance norm without affine -> CycleGAN uses bias=True
        seq = [wrap(nn.Conv2d(input_nc, ndf, 4, stride=2, padding=1)), nn.LeakyReLU(0.2, True)]
        nf_mult = 1
        for n in range(1, n_layers):
            prev, nf_mult = nf_mult, min(2 ** n, 8)
            seq += [wrap(nn.Conv2d(ndf * prev, ndf * nf_mult, 4, stride=2, padding=1, bias=bias)),
                    norm(ndf * nf_mult), nn.LeakyReLU(0.2, True)]
        prev, nf_mult = nf_mult, min(2 ** n_layers, 8)
        seq += [wrap(nn.Conv2d(ndf * prev, ndf * nf_mult, 4, stride=1, padding=1, bias=bias)),
                norm(ndf * nf_mult), nn.LeakyReLU(0.2, True)]
        seq += [wrap(nn.Conv2d(ndf * nf_mult, 1, 4, stride=1, padding=1))]
        self.model = nn.Sequential(*seq)

    def forward(self, x):
        return self.model(x)


# --------------------------------------------------------------------------
# SUNetGAN generator (Table 1)
# --------------------------------------------------------------------------
class SelfAttention(nn.Module):
    """SAGAN self-attention (Zhang et al., 2019): out = gamma * attn(x) + x, gamma starts at 0."""

    def __init__(self, in_dim):
        super().__init__()
        self.query = nn.Conv2d(in_dim, in_dim // 8, 1)
        self.key = nn.Conv2d(in_dim, in_dim // 8, 1)
        self.value = nn.Conv2d(in_dim, in_dim, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        b, c, h, w = x.size()
        q = self.query(x).view(b, -1, h * w).permute(0, 2, 1)   # B x N x C'
        k = self.key(x).view(b, -1, h * w)                       # B x C' x N
        attn = self.softmax(torch.bmm(q, k))                     # B x N x N
        v = self.value(x).view(b, -1, h * w)                     # B x C x N
        out = torch.bmm(v, attn.permute(0, 2, 1)).view(b, c, h, w)
        return self.gamma * out + x


class SPSEAResnetBlock(nn.Module):
    """SP_SEA_ResnetBlock of Table 1.

    ResNet path : pad, SN conv3x3, norm, ReLU, [Dropout 0.5], pad, SN conv3x3, norm
    SA path     : SelfAttention, conv3x3, norm, ReLU          (omitted if use_sa=False)
    output      : input + ResNet path + SA path
    """

    def __init__(self, dim, norm_layer, use_dropout=True, sn=True, use_sa=True):
        super().__init__()
        wrap = spectral_norm if sn else (lambda m: m)
        bias = use_bias(norm_layer)
        layers = [nn.ReflectionPad2d(1), wrap(nn.Conv2d(dim, dim, 3, bias=bias)), norm_layer(dim), nn.ReLU(True)]
        if use_dropout:
            layers.append(nn.Dropout(0.5))
        layers += [nn.ReflectionPad2d(1), wrap(nn.Conv2d(dim, dim, 3, bias=bias)), norm_layer(dim)]
        self.conv_block = nn.Sequential(*layers)
        self.sa_path = nn.Sequential(SelfAttention(dim), nn.Conv2d(dim, dim, 3, padding=1, bias=bias),
                                     norm_layer(dim), nn.ReLU(True)) if use_sa else None

    def forward(self, x):
        out = x + self.conv_block(x)
        if self.sa_path is not None:
            out = out + self.sa_path(x)
        return out


def use_bias(norm_layer):
    """Official CycleGAN rule: no conv bias before BatchNorm (it has its own shift)."""
    return getattr(norm_layer, "func", norm_layer) is not nn.BatchNorm2d


def _cbr(cin, cout, norm_layer):
    return [nn.Conv2d(cin, cout, 3, stride=1, padding=1, bias=use_bias(norm_layer)), norm_layer(cout), nn.ReLU(True)]


class SUNetGenerator(nn.Module):
    """SUNetGAN generator (Table 1): encoder, 3 SP_SEA blocks, multi-scale skips, decoder.

    Shapes for a 256x256 input:
      x1 64x256x256 -> x2 128x128x128 -> x3 256x64x64 -> x4 256x64x64 (blocks)
      cat[x4,x3] 512 -> ConvT -> x5 128x128x128
      cat[x5,x2] 256 -> conv,conv -> 128x128x128 -> ConvT -> x8 64x256x256
      cat[x8,x1] 128 -> conv,conv -> 64x256x256 -> pad, conv7x7 -> 3x256x256, Tanh
    """

    def __init__(self, input_nc=3, output_nc=3, ngf=64, n_blocks=3, use_dropout=True,
                 sn="full", use_sa=True):
        """sn: 'full' (encoder downsampling convs + block convs, Table 1),
        'blocks' (block convs only; our assumed 'partial SN' for netG_E), or 'none'."""
        super().__init__()
        assert sn in ("full", "blocks", "none")
        norm_layer = nn.BatchNorm2d
        b = use_bias(norm_layer)   # False: every conv below except the output conv feeds a BatchNorm
        enc_wrap = spectral_norm if sn == "full" else (lambda m: m)
        self.enc1 = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(input_nc, ngf, 7, bias=b), norm_layer(ngf), nn.ReLU(True))
        self.enc2 = nn.Sequential(enc_wrap(nn.Conv2d(ngf, ngf * 2, 3, stride=2, padding=1, bias=b)), norm_layer(ngf * 2), nn.ReLU(True))
        self.enc3 = nn.Sequential(enc_wrap(nn.Conv2d(ngf * 2, ngf * 4, 3, stride=2, padding=1, bias=b)), norm_layer(ngf * 4), nn.ReLU(True))
        self.blocks = nn.Sequential(*[SPSEAResnetBlock(ngf * 4, norm_layer, use_dropout, sn=(sn != "none"), use_sa=use_sa)
                                      for _ in range(n_blocks)])
        self.up1 = nn.Sequential(nn.ConvTranspose2d(ngf * 8, ngf * 2, 3, stride=2, padding=1, output_padding=1, bias=b),
                                 norm_layer(ngf * 2), nn.ReLU(True))
        self.fuse1 = nn.Sequential(*_cbr(ngf * 4, ngf * 2, norm_layer), *_cbr(ngf * 2, ngf * 2, norm_layer))
        self.up2 = nn.Sequential(nn.ConvTranspose2d(ngf * 2, ngf, 3, stride=2, padding=1, output_padding=1, bias=b),
                                 norm_layer(ngf), nn.ReLU(True))
        self.fuse2 = nn.Sequential(*_cbr(ngf * 2, ngf, norm_layer), *_cbr(ngf, ngf, norm_layer))
        self.out = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(ngf, output_nc, 7), nn.Tanh())

    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)
        x4 = self.blocks(x3)
        x5 = self.up1(torch.cat([x4, x3], 1))
        x7 = self.fuse1(torch.cat([x5, x2], 1))
        x8 = self.up2(x7)
        y = self.fuse2(torch.cat([x8, x1], 1))
        return self.out(y)


# --------------------------------------------------------------------------
# Official CycleGAN/pix2pix U-Net ('unet_256'), used for netG_A. netG_A is trained
# in the CycleGAN pipeline, so it takes the CycleGAN defaults: instance norm
# (no affine, conv bias on) and no dropout.
# --------------------------------------------------------------------------
INSTANCE_NORM = functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)


class UnetSkipConnectionBlock(nn.Module):
    def __init__(self, outer_nc, inner_nc, input_nc=None, submodule=None,
                 outermost=False, innermost=False, norm_layer=INSTANCE_NORM, use_dropout=False):
        super().__init__()
        self.outermost = outermost
        input_nc = outer_nc if input_nc is None else input_nc
        b = use_bias(norm_layer)
        downconv = nn.Conv2d(input_nc, inner_nc, 4, stride=2, padding=1, bias=b)
        downrelu, downnorm = nn.LeakyReLU(0.2, True), norm_layer(inner_nc)
        uprelu, upnorm = nn.ReLU(True), norm_layer(outer_nc)
        if outermost:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc, 4, stride=2, padding=1)
            model = [downconv, submodule, uprelu, upconv, nn.Tanh()]
        elif innermost:
            upconv = nn.ConvTranspose2d(inner_nc, outer_nc, 4, stride=2, padding=1, bias=b)
            model = [downrelu, downconv, uprelu, upconv, upnorm]
        else:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc, 4, stride=2, padding=1, bias=b)
            model = [downrelu, downconv, downnorm, submodule, uprelu, upconv, upnorm]
            if use_dropout:
                model.append(nn.Dropout(0.5))
        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x) if self.outermost else torch.cat([x, self.model(x)], 1)


class UnetGenerator(nn.Module):
    def __init__(self, input_nc=3, output_nc=3, num_downs=8, ngf=64, use_dropout=False):
        super().__init__()
        block = UnetSkipConnectionBlock(ngf * 8, ngf * 8, innermost=True)
        for _ in range(num_downs - 5):
            block = UnetSkipConnectionBlock(ngf * 8, ngf * 8, submodule=block, use_dropout=use_dropout)
        block = UnetSkipConnectionBlock(ngf * 4, ngf * 8, submodule=block)
        block = UnetSkipConnectionBlock(ngf * 2, ngf * 4, submodule=block)
        block = UnetSkipConnectionBlock(ngf, ngf * 2, submodule=block)
        self.model = UnetSkipConnectionBlock(output_nc, ngf, input_nc=input_nc, submodule=block, outermost=True)

    def forward(self, x):
        return self.model(x)


GENERATORS = {
    "resnet9": lambda: ResnetGenerator(n_blocks=9, use_dropout=False),
    "unet256": lambda: UnetGenerator(num_downs=8, use_dropout=False),
    "sunet_plain": lambda: SUNetGenerator(n_blocks=3, sn="none", use_sa=False),
    "sunet_sa": lambda: SUNetGenerator(n_blocks=3, sn="none", use_sa=True),
    "resnet9_sa": lambda: ResnetGenerator(n_blocks=9, use_dropout=False, use_sa=True),
    "sunet_sn_part": lambda: SUNetGenerator(n_blocks=3, sn="blocks", use_sa=True),
    "sunet": lambda: SUNetGenerator(n_blocks=3, sn="full", use_sa=True),
}


def define_G(name):
    if name not in GENERATORS:
        raise ValueError(f"unknown generator {name}")
    return init_weights(GENERATORS[name]())


def define_D(name):
    if name == "basic":
        net = NLayerDiscriminator(sn=False)
    elif name == "sn":
        net = NLayerDiscriminator(sn=True)
    else:
        raise ValueError(f"unknown discriminator {name}")
    return init_weights(net)


def count_params(net):
    return sum(p.numel() for p in net.parameters())
