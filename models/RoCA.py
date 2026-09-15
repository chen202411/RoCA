import torch
import torch.nn as nn
import torch.nn.functional as F


class RoCA(nn.Module):
    def __init__(
            self,
            encoder,
            encoder_freeze,
            bottleneck,
            decoder,
    ) -> None:
        super(RoCA, self).__init__()
        self.encoder = encoder
        self.encoder.layer4 = None
        self.encoder.fc = None

        self.encoder_freeze = encoder_freeze
        self.encoder_freeze.layer4 = None
        self.encoder_freeze.fc = None
        for param in self.encoder_freeze.parameters():
            param.requires_grad = False
        self.bottleneck = bottleneck
        self.decoder = decoder
        # self.pool = nn.AdaptiveMaxPool2d((1, 1))
        # self.mlp = nn.Linear(2048, 3)


    def forward(self, img, aug_img = None, phase='train'):
        en = self.encoder(img)
        with torch.no_grad():
            en_freeze = self.encoder_freeze(img)
        en_2 = [torch.cat([a, b], dim=0) for a, b in zip(en, en_freeze)]
        de = self.decoder(self.bottleneck(en_2))

        de = [a.chunk(dim=0, chunks=2) for a in de]
        de = [de[0][0], de[1][0], de[2][0], de[3][1], de[4][1], de[5][1]]
        if phase in 'train':
            en2 = self.encoder(aug_img)
            with torch.no_grad():
                en_freeze2 = self.encoder_freeze(aug_img)
            en_aug = [torch.cat([a, b], dim=0) for a, b in zip(en2, en_freeze2)]
            de2 = self.decoder(self.bottleneck(en_aug))
            de2 = [a.chunk(dim=0, chunks=2) for a in de2]
            de2 = [de2[0][0], de2[1][0], de2[2][0], de2[3][1], de2[4][1], de2[5][1]]
            return en_freeze + en, de,  en_freeze2 + en2, de2

        return en_freeze + en, de

    def train(self, mode=True, encoder_bn_train=True):
        self.training = mode
        if mode is True:
            if encoder_bn_train:
                self.encoder.train(True)
            else:
                self.encoder.train(False)
            self.encoder_freeze.train(False)  # the frozen encoder is eval()
            self.bottleneck.train(True)
            self.decoder.train(True)
        else:
            self.encoder.train(False)
            self.encoder_freeze.train(False)
            self.bottleneck.train(False)
            self.decoder.train(False)
        return self
