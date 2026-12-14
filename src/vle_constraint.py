# NIST-developed software is provided by NIST as a public service. You may use, copy and distribute copies of the software in any medium, provided that you keep intact this entire notice. You may improve, modify and create derivative works of the software or any portion of the software, and you may copy and distribute such modifications or works. Modified works should carry a notice stating that you changed the software and should note the date and nature of any such change. Please explicitly acknowledge the National Institute of Standards and Technology as the source of the software.

# NIST-developed software is expressly provided "AS IS." NIST MAKES NO WARRANTY OF ANY KIND, EXPRESS, IMPLIED, IN FACT OR ARISING BY OPERATION OF LAW, INCLUDING, WITHOUT LIMITATION, THE IMPLIED WARRANTY OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, NON-INFRINGEMENT AND DATA ACCURACY. NIST NEITHER REPRESENTS NOR WARRANTS THAT THE OPERATION OF THE SOFTWARE WILL BE UNINTERRUPTED OR ERROR-FREE, OR THAT ANY DEFECTS WILL BE CORRECTED. NIST DOES NOT WARRANT OR MAKE ANY REPRESENTATIONS REGARDING THE USE OF THE SOFTWARE OR THE RESULTS THEREOF, INCLUDING BUT NOT LIMITED TO THE CORRECTNESS, ACCURACY, RELIABILITY, OR USEFULNESS OF THE SOFTWARE.

# You are solely responsible for determining the appropriateness of using and distributing the software and you assume all risks associated with its use, including but not limited to the risks and costs of program errors, compliance with applicable laws, damage to or loss of data, programs or equipment, and the unavailability or interruption of operation. This software is not intended to be used in any situation where a failure could cause risk of injury or damage to property. The software developed by NIST employees is not subject to copyright protection within the United States.

import numpy as np
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float64)

class GaussLegendreVLELoss(nn.Module):
    def __init__(self, rho_c: float, T_c: float, R: float, n_nodes: int = 16):
        """
        Computes VLE loss (equal pressure & chemical potential) using Gauss-Legendre quadrature.

        Args:
            rho_c: Critical density (e.g., mol/L or kg/m^3, matching R units)
            T_c: Critical temperature (K)
            R: Specific or universal gas constant matching rho_c and p_sat units
            n_nodes: Number of Gauss-Legendre quadrature nodes (16 is accurate to ~1e-14)
        """
        super().__init__()
        self.rho_c = rho_c
        self.T_c = T_c
        self.R = R

        # Precompute Gauss-Legendre nodes and weights on [-1, 1]
        nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
        self.register_buffer("nodes", torch.tensor(nodes, dtype=torch.float64))      # [M]
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float64))  # [M]

    def forward(
        self,
        model: nn.Module,
        tau: torch.Tensor,
        delta_vap: torch.Tensor,
        delta_liq: torch.Tensor,
        pr: torch.Tensor,
        device
    ):
        """
        Args:
            model: Neural network taking [delta, tau] -> [alpha_r_delta, alpha_r_tau]
            tau: Inverse reduced temperature T_c / T, shape [N, 1]
            delta_vap: Saturated vapor reduced density (rho'' / rho_c), shape [N, 1]
            delta_liq: Saturated liquid reduced density (rho' / rho_c), shape [N, 1]
            pr: Optional experimental reduced vapor pressure, shape [N, 1]
        """
        batch_size = tau.shape[0]
        M = self.nodes.shape[0]

        # 1. Evaluate network at saturated vapor (delta'') and saturated liquid (delta')
        a_d_vap = model(torch.cat([delta_vap, tau], dim=-1))[:, 0:1]
        a_d_liq = model(torch.cat([delta_liq, tau], dim=-1))[:, 0:1]

        # Dimensionless pressure factor: Z * delta = delta * (1 + delta * alpha^r_delta)
        z_delta_vap = delta_vap * (1.0 + delta_vap * a_d_vap)
        z_delta_liq = delta_liq * (1.0 + delta_liq * a_d_liq)

        # 2. Gauss-Legendre quadrature between delta_vap and delta_liq
        mid = 0.5 * (delta_liq + delta_vap)       # [N, 1]
        half_len = 0.5 * (delta_liq - delta_vap)  # [N, 1]

        # Map nodes to [delta_vap, delta_liq] -> shape [N, M]
        usq = self.nodes.unsqueeze(0).to(device)

        delta_quad = mid + half_len * self.nodes.unsqueeze(0).to(device)
        tau_quad = tau.expand(-1, M)

        # Flatten to [N * M, 2] for a single batched forward pass
        quad_inputs = torch.stack([delta_quad.reshape(-1), tau_quad.reshape(-1)], dim=-1)
        a_d_quad = model(quad_inputs)[:, 0].view(batch_size, M)

        # Integrate: delta_alpha_r = alpha^r(delta_liq, tau) - alpha^r(delta_vap, tau)
        delta_alpha_r = half_len * torch.sum(a_d_quad * self.weights.unsqueeze(0).to(device), dim=-1, keepdim=True)

        # 3. Chemical potential residual (Maxwell equal-area condition)
        # Clamp ratio slightly for numerical safety during early epochs
        density_ratio = torch.clamp(delta_liq / torch.clamp(delta_vap, min=1e-12), min=1e-12)
        chem_pot_res = (
            torch.log(density_ratio)
            + (delta_liq * a_d_liq - delta_vap * a_d_vap)
            + delta_alpha_r
        )
        loss_chem_pot = torch.mean(chem_pot_res ** 2)

        # 4. Pressure equality residual
        if pr is not None:
            # Target dimensionless pressure: p_sat * tau / (rho_c * R * T_c)
            # z_delta_target = (p_sat_exp * tau) / (self.rho_c * self.R * self.T_c)
            z_delta_target = pr
            # Relative pressure error prevents low-temperature vapor pressures from being ignored
            loss_p_vap = torch.mean(((z_delta_vap - z_delta_target) / z_delta_target) ** 2)
            loss_p_liq = torch.mean(((z_delta_liq - z_delta_target) / z_delta_target) ** 2)
            loss_pressure = 0.5 * (loss_p_vap + loss_p_liq)
        else:
            # When p_sat is unknown, enforce p_liq == p_vap directly
            p_scale = torch.clamp(z_delta_vap.detach(), min=1e-8)
            loss_pressure = torch.mean(((z_delta_liq - z_delta_vap) / p_scale) ** 2)

        #return loss_pressure + loss_chem_pot
        return loss_chem_pot
