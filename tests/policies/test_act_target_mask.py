import pytest
import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy


def test_target_mask_conditions_actions_without_entering_rgb_backbone(tmp_path):
    camera = "observation.images.camera"
    config = ACTConfig(
        device="cpu",
        pretrained_backbone_weights=None,
        concat_target_mask=True,
        separate_mask_encoder=True,
        chunk_size=4,
        n_action_steps=4,
        dim_model=32,
        dim_feedforward=64,
        n_encoder_layers=1,
        n_decoder_layers=1,
        n_vae_encoder_layers=1,
        input_features={
            camera: PolicyFeature(FeatureType.VISUAL, (4, 96, 128)),
            "observation.state": PolicyFeature(FeatureType.STATE, (20,)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (10,))},
    )
    policy = ACTPolicy(config)
    assert policy.model.backbone.conv1.in_channels == 3
    images = torch.rand(1, 4, 96, 128).repeat(2, 1, 1, 1)
    images[:, 3].zero_()
    images[0, 3, 40:60, 20:40] = 1
    images[1, 3, 40:60, 80:100] = 1
    observations = {camera: images, "observation.state": torch.zeros(2, 20)}
    predictions = policy.predict_action_chunk(observations)
    assert not torch.allclose(predictions[0], predictions[1])

    policy.save_pretrained(tmp_path)
    restored = ACTPolicy.from_pretrained(tmp_path, strict=True)
    torch.testing.assert_close(restored.predict_action_chunk(observations), predictions)
    policy.train()
    loss, _ = policy(
        {
            **observations,
            "action": torch.zeros(2, 4, 10),
            "action_is_pad": torch.zeros(2, 4, dtype=torch.bool),
        }
    )
    loss.backward()
    for parameter in policy.model.mask_encoder.parameters():
        assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0

    config.concat_target_mask = False
    with pytest.raises(ValueError, match="concat_target_mask"):
        config.validate_features()
