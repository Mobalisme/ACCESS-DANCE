"""Differentiable candidate positions/weights, valid coverage and sampling axes."""
from pathlib import Path
import math
import sys
import unittest

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import access_dance_07_particles as particles


class ParticleTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(42)

    def volume(self,n=3):
        d,r,q=torch.meshgrid(torch.arange(-3.,4.),torch.arange(-3.,4.),torch.arange(-3.,4.),indexing="ij")
        volume=torch.stack((q,r,d,q*r,r*d,d*q,q*q+r*r+d*d,torch.cos(r)+.1*q))[None]
        return volume.expand(n,-1,-1,-1,-1).clone()

    def features(self):
        x=torch.zeros(2,4,9,8)
        x[...,0]=torch.linspace(-.8,.8,9);x[...,1]=torch.linspace(.5,-.5,9);x[...,2]=torch.linspace(-.5,.5,9)
        x[...,6:]=1
        return x.reshape(2,4,72),torch.tensor([4,2])

    def model(self,kind="adaptive_particle_gru"):
        return particles.make_model(kind,dict(input_size=72,hidden_size=8,num_classes=4),particles.depth.lattice_config(),particles.PARTICLE_CONFIG)

    def test_candidates_are_distinct_bounded_and_weights_normalized(self):
        kernel=particles.AdaptiveParticleKernel()
        _,offsets,weights=kernel(self.volume(),torch.tensor([.5,.75,1.]))
        self.assertEqual(tuple(offsets.shape),(3,5,3))
        self.assertTrue(bool((offsets.abs()<.75).all()))
        self.assertEqual(len(torch.unique(offsets[0],dim=0)),5)
        self.assertTrue(bool((weights>0).all()))
        torch.testing.assert_close(weights.sum(1),torch.ones(3))

    def test_trilinear_sampler_uses_q_r_depth_order_and_position_gradients(self):
        volume=self.volume(1)
        offsets=torch.tensor([[[.2,-.3,.4],[-.1,.25,-.2]]],requires_grad=True)
        sampled=particles.AdaptiveParticleKernel.sample_volume(volume,offsets)
        torch.testing.assert_close(sampled[...,:3],offsets,rtol=1e-5,atol=1e-6)
        sampled[...,:3].sum().backward()
        torch.testing.assert_close(offsets.grad,torch.ones_like(offsets),rtol=1e-5,atol=1e-6)

    def test_candidate_and_weight_parameters_receive_loss_gradients(self):
        kernel=particles.AdaptiveParticleKernel()
        pooled,_,_=kernel(self.volume(),torch.tensor([.5,.75,1.]))
        (pooled*torch.arange(1.,9.)).sum().backward()
        self.assertTrue(bool((kernel.base_offsets.grad.abs()>1e-8).all()))
        for network in (kernel.offset_mlp,kernel.weight_mlp):
            self.assertGreater(max(float(p.grad.abs().max()) for p in network.parameters()),1e-8)

    def test_optimizer_changes_candidates_and_weights_on_fixed_features(self):
        kernel=particles.AdaptiveParticleKernel()
        volume=self.volume();visibility=torch.tensor([.5,.75,1.])
        before,initial_offsets,initial_weights=kernel(volume,visibility)
        target=torch.tensor([[.3,.2,.1,0,0,0,.5,1.]]).expand(3,-1)
        initial_loss=float(((before-target)**2).mean().detach())
        optimizer=torch.optim.Adam(kernel.parameters(),lr=.01)
        for _ in range(60):
            optimizer.zero_grad();pooled,_,_=kernel(volume,visibility)
            loss=((pooled-target)**2).mean();loss.backward();optimizer.step()
        after,offsets,weights=kernel(volume,visibility)
        self.assertLess(float(((after-target)**2).mean().detach()),initial_loss*.3)
        self.assertGreater(float((offsets-initial_offsets).abs().max().detach()),1e-4)
        self.assertGreater(float((weights-initial_weights).abs().max().detach()),1e-4)

    def test_context_visibility_changes_candidate_positions_and_weights(self):
        kernel=particles.AdaptiveParticleKernel()
        _,offsets,weights=kernel(self.volume(2),torch.tensor([.5,1.]))
        self.assertGreater(float((offsets[0]-offsets[1]).abs().max().detach()),1e-6)
        self.assertGreater(float((weights[0]-weights[1]).abs().max().detach()),1e-6)

    def test_lattice_candidates_convert_to_physical_shoulder_coordinates(self):
        grid=particles.depth.lattice_config()
        coordinates=torch.tensor([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        spacing=.5*math.sqrt(2/math.sqrt(3))
        expected=torch.tensor([[spacing,0,0],[spacing/2,spacing*math.sqrt(3)/2,0],[0,0,.5]])
        torch.testing.assert_close(particles.lattice_to_xyz(coordinates,grid),expected)

    def test_backbone_initialization_matches_hex_depth_control(self):
        torch.manual_seed(42);control=self.model("hex_depth_gru")
        torch.manual_seed(42);adaptive=self.model()
        for key,value in control.state_dict().items():
            torch.testing.assert_close(value,adaptive.state_dict()[key],rtol=0,atol=0)
        self.assertEqual(sum(p.numel() for p in adaptive.parameters())-sum(p.numel() for p in control.parameters()),675)

    def test_extra_halo_preserves_center_feature_and_supports_fractional_sampling(self):
        x,lengths=self.features();control=self.model("hex_depth_gru").eval()
        adaptive=self.model().eval();adaptive.load_state_dict(control.state_dict(),strict=False)
        old_tiles,_,_,_=control.rasterize_local(x,lengths)
        new_tiles,frames,_,_,_=adaptive.query_features(x,lengths)
        self.assertEqual(tuple(new_tiles.shape[1:]),(17,7,7,7))
        self.assertEqual(len(frames),54)
        with torch.no_grad():
            torch.testing.assert_close(control.encode_tiles(old_tiles),adaptive.encode_volume(new_tiles)[:,:,3,3,3],rtol=1e-5,atol=1e-6)

    def test_padding_and_other_samples_do_not_change_prediction(self):
        x,lengths=self.features();model=self.model().eval()
        extra=torch.cat((x,torch.ones(2,3,72)*999),dim=1);extra[1,2:]=999
        far=x.clone();far[1].reshape(4,9,8)[...,:3]+=999
        with torch.no_grad():
            torch.testing.assert_close(model(x,lengths),model(extra,lengths),rtol=1e-6,atol=1e-6)
            torch.testing.assert_close(model(x[:1],lengths[:1]),model(far,lengths)[:1],rtol=1e-6,atol=1e-6)

    def test_far_xyz_keeps_all_valid_queries_and_invalid_input_has_no_particles(self):
        x,lengths=self.features();model=self.model().eval()
        x.reshape(2,4,9,8)[...,:3]+=10000
        tiles,frames,_,_,_=model.query_features(x,lengths)
        self.assertEqual(len(frames),54)
        self.assertEqual(tiles[0].numel(),17*343)
        x.reshape(2,4,9,8)[...,7]=0
        self.assertEqual(len(model.query_features(x,lengths)[0]),0)
        with torch.no_grad():self.assertTrue(bool(torch.isfinite(model(x,lengths)).all()))


if __name__=="__main__":unittest.main()
