# NIST-developed software is provided by NIST as a public service. You may use, copy and distribute copies of the software in any medium, provided that you keep intact this entire notice. You may improve, modify and create derivative works of the software or any portion of the software, and you may copy and distribute such modifications or works. Modified works should carry a notice stating that you changed the software and should note the date and nature of any such change. Please explicitly acknowledge the National Institute of Standards and Technology as the source of the software.

# NIST-developed software is expressly provided "AS IS." NIST MAKES NO WARRANTY OF ANY KIND, EXPRESS, IMPLIED, IN FACT OR ARISING BY OPERATION OF LAW, INCLUDING, WITHOUT LIMITATION, THE IMPLIED WARRANTY OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, NON-INFRINGEMENT AND DATA ACCURACY. NIST NEITHER REPRESENTS NOR WARRANTS THAT THE OPERATION OF THE SOFTWARE WILL BE UNINTERRUPTED OR ERROR-FREE, OR THAT ANY DEFECTS WILL BE CORRECTED. NIST DOES NOT WARRANT OR MAKE ANY REPRESENTATIONS REGARDING THE USE OF THE SOFTWARE OR THE RESULTS THEREOF, INCLUDING BUT NOT LIMITED TO THE CORRECTNESS, ACCURACY, RELIABILITY, OR USEFULNESS OF THE SOFTWARE.

# You are solely responsible for determining the appropriateness of using and distributing the software and you assume all risks associated with its use, including but not limited to the risks and costs of program errors, compliance with applicable laws, damage to or loss of data, programs or equipment, and the unavailability or interruption of operation. This software is not intended to be used in any situation where a failure could cause risk of injury or damage to property. The software developed by NIST employees is not subject to copyright protection within the United States.

import sys
if sys.version_info[0] < 3:
    print('Python3 required')
    sys.exit(1)

import argparse
import os

import numpy as np
import skimage.io
import warnings
import torch
from tifffile import imread
from tifffile import imwrite
from resnet_linear import ResNet18

pcrit = 4.8722
vcrit = 6.856886685
tcrit = 305.322
R = 8.314472
deltav = 0.0001
molwt = 0.03006904 # kg/mol

def _inference(img, model, device):
    batch_data = img
    batch_data = batch_data.reshape((1,2))
    with torch.set_grad_enabled(True):
        batch_data = torch.Tensor(batch_data).to(device)
        batch_data.requires_grad_(True)
        sm = model(batch_data)

        jacobians = []
        for i in range(2):
            grad_outputs = torch.zeros_like(sm)
            grad_outputs[:, i] = 1.0
            grad = torch.autograd.grad(
            outputs=sm,
            inputs=batch_data,
            grad_outputs=grad_outputs,
            retain_graph=True,
            create_graph=True
            )[0]

            jacobians.append(grad.unsqueeze(1))

        sm = sm.cpu()
        jacobian = torch.cat(jacobians, dim=1)

    sm = sm.detach().numpy()
    sm = np.squeeze(sm)
    pred = sm
    jacobian = jacobian.cpu()
    jacobian = jacobian.detach().numpy()

    return pred, jacobian


def inference(saved_model_filepath, image_folder, output_folder, image_format, use_intensity_scaling):
    # create output filepath
    if not os.path.exists(output_folder):
        os.mkdir(output_folder)

    fname = '../python/test_1.18w.csv' # pr,vr,tr,dadv,dadt,ur,daodt,wt

    lines = [line.strip() for line in open(fname) if line.strip()]
    print('number of lines',len(lines))
    nlines = len(lines)
    num_in = nlines
    cc = 0
    xdata = np.zeros(shape=(10,nlines))
    row = 0
    for line in range(0,nlines):
        l2 = lines[line].replace(',',' ')
        ss = l2.split()
        for j in range(0,9):
            xdata[j,row] = np.float64(ss[j])
        row += 1

    model = ResNet18(2)
    checkpoint = torch.load(saved_model_filepath)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    pcrit = 4.8722
    vcrit = 6.856886685
    tcrit = 305.322
    R = .008314472
    input = np.zeros(shape=(2))
    output = np.zeros(shape=(1))
    diffs = np.zeros(shape=(300000))
    percp = np.zeros(shape=(300000))
    percu = np.zeros(shape=(300000))
    percw = np.zeros(shape=(300000))
    percp2 = np.zeros(shape=(300000))
    percu2 = np.zeros(shape=(300000))
    percw2 = np.zeros(shape=(300000))
    perw = np.zeros(shape=(300000))
    dcnt = 0
    c1 = (vcrit*tcrit*R/pcrit)
    ofile = open('test.csv','w')
    cc = 0
    for i in range(0,row):
        tr = xdata[2,i]
        input[0] = xdata[1,i] # vr
        input[1] = xdata[2,i] # tr
        da, jacobian = _inference(input, model, device)
        dadv = da[0] * 1.0
        dadt = da[1] * 10.0

        dadvv = jacobian[0,0,0] * 1.0
        dadvt = jacobian[0,0,1] * 1.0
        dadtt = jacobian[0,1,1] * 10.0
        dadtv = jacobian[0,1,0] * 10.0

        oldu = xdata[5,i]
        da0dt = xdata[6,i]
        vr = xdata[1,i]
        tr = xdata[2,i]
        w2rt = xdata[7,i]
        da0dtt = xdata[8,i]
        treal = tcrit/tr
        w2 = w2rt * R * treal/ molwt
        worig = np.sqrt(w2)

        term1 = 1.0 + 2.0*vr*dadv + vr*vr*dadvv
        term2 = 1.0 + vr*dadv - vr*tr*dadvt
        term2 = term2*term2
        term3 = tr*tr*(da0dtt + dadtt)
        neww2 = term1 - (term2/term3)
        nw = neww2 * R * treal / molwt
        w = np.sqrt(nw)
        percw[dcnt] = abs((w2rt-neww2)/w2rt)
        percw2[dcnt] = ((w2rt-neww2)/w2rt)
        perw[dcnt] = abs((worig-w)/worig)

        oldp = xdata[0,i]
        newp = c1 * (vr/tr) * (1.0 + (vr*dadv))
        percp[dcnt] = abs((oldp-newp)/oldp)
        percp2[dcnt] = ((oldp-newp)/oldp)

        newu = da0dt + tr*dadt
        percu[dcnt] = abs((oldu-newu)/oldu)
        percu2[dcnt] = ((oldu-newu)/oldu)
        tt = str(oldp)+','+str(vr)+','+str(tr)+','+str(xdata[3,i])+','+str(xdata[4,i])+','+str(oldu)+','+str(da0dt)+','+str(w2rt)+','+str(da0dtt)+','+str(percp[dcnt])+','+str(percu[dcnt])+','+str(percw[dcnt])+'\n'
        ofile.write(tt)
        cc += 1
        dcnt += 1
    diffs = diffs[0:dcnt]
    percp = percp[0:dcnt]
    percu = percu[0:dcnt]
    percw = percw[0:dcnt]
    perw = perw[0:dcnt]
    ofile.close()

def main():
    # Setup the Argument parsing
    parser = argparse.ArgumentParser(prog='inference', description='Script which inferences a folder of images using a unet model')

    parser.add_argument('--model', dest='saved_model_filepath', type=str,
                        help='SavedModel filepath to the  model to use', required=True)
    parser.add_argument('--imageDir', dest='image_dir', type=str, help='filepath to the directory containing the images', required=True)
    parser.add_argument('--outputDir', dest='output_dir', type=str, help='Folder where outputs will be saved (Required)', required=True)
    # added for the concrete project
    parser.add_argument('--useIntensityScaling', dest='use_intensity_scaling', type=str,
                        help='whether to use intensity scaling when inferring [YES, NO]', default="YES")

    print('Arguments:')
    args = parser.parse_args()

    saved_model_filepath = args.saved_model_filepath
    output_dir = args.output_dir
    image_dir = args.image_dir
    use_intensity_scaling = args.use_intensity_scaling
    use_intensity_scaling = use_intensity_scaling.upper() == "YES"

    print('model = {}'.format(saved_model_filepath))
    print('imageDir = {}'.format(image_dir))
    print('outputDir = {}'.format(output_dir))
    print('use_intensity_scaling = {}'.format(use_intensity_scaling))

    image_format = 'tif'

    inference(saved_model_filepath, image_dir, output_dir, image_format, use_intensity_scaling)


if __name__ == "__main__":
    main()
