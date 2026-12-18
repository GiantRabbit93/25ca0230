from torch import cat
from torch.nn import Module
class Encoder(Module):
    """画像列をフレームごとの特徴に変換する。

    vision は各フレームから特徴を抽出する。recurrent に単方向かつ batch_first=True の GRU を渡すと、その出力を画像特徴に連結する。
    pooling は GRU に渡す特徴に適用し、連結する画像特徴にはプーリング前の特徴を使う。
    """

    def __init__(self, vision, pooling=None, recurrent=None):
        super().__init__()
        self.vision = vision
        self.pooling = pooling
        self.recurrent = recurrent
    def forward(self, image, hidden=None, done=None):
        """特徴テンソル (B, T, F) と最終隠れ状態を返す。

        image は (B, T, H, W, C) の画素値を受け取り、255 で正規化する。
        hidden は GRU の初期隠れ状態。省略するとゼロから開始する。
        done は形状 (B, T) の真偽値マスク。True のステップの出力を計算した直後に、対応するバッチ要素の隠れ状態をゼロに戻す。
        GRU を使わない場合は、画像特徴と None を返す。
        """
        assert image.ndim == 5
        image = image.div(255)
        image = image.permute(0, 1, 4, 2, 3) # [バッチ、ステップ、高さ、横幅、チャンネル] から [バッチ、ステップ、チャンネル、高さ、横幅] まで
        batches, steps, channels, height, width = image.shape
        feature_list = list()
        # vision
        image = self.vision(image.reshape(batches*steps, channels, height, width))
        feature = image.reshape(batches, steps, -1)
        feature_list.append(feature)
        # pooling
        if self.pooling is not None:
            image = self.pooling(image)
            feature = image.reshape(batches, steps, -1)
        # recurrent
        if self.recurrent is not None:
            if done is None:
                recurrent_feature, hidden = self.recurrent(feature, hidden)
            else:
                assert done.shape == (batches, steps)
                recurrent_feature = feature.new_zeros(batches, steps, self.recurrent.hidden_size)
                for t in range(steps):
                    recurrent_feature[:, t:t+1, :], hidden = self.recurrent(feature[:, t:t+1, :], hidden)
                    hidden = hidden.masked_fill(done[None, :, t:t+1].bool(), 0)
            feature_list.append(recurrent_feature)
        feature = cat(feature_list, 2)
        # feature.shape == [バッチ、ステップ、特徴]
        return feature, hidden if self.recurrent is not None else None
