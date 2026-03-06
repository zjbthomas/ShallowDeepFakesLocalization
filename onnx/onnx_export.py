import argparse
import os
import sys

import torch.nn as nn
import torch.nn.functional as F

import torch.onnx 
from torch.onnx import register_custom_op_symbolic
from torch.onnx import symbolic_helper

from config import get_config
from models.upernet import EncoderDecoder

def parse_args():
    parser = argparse.ArgumentParser(description='Evaluation')
    parser.add_argument('--vssd_size', choices=['micro', 'tiny', 'small', 'base'], default='micro', help='model selection')
    parser.add_argument('--vssd_config', type=str, default='./config/vssd/vssd_micro_e300.yaml', help='config for VSSD')
    parser.add_argument('--vssd_ckpt', type=str, default='./pretrained/vssd_micro_best.pth', help='ckpt for VSSD')
    parser.add_argument('--load_path', type=str, help='path to the pretrained model')
    parser.add_argument("--image_size", type=int, default=512, help="size of the images for prediction")
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = parse_args()
    print(args)

    onnx_file_name = "ours.onnx"

    model = model = EncoderDecoder(n_classes=1, img_size=args.image_size, bayar=True, model_size=args.vssd_size, config=get_config(args.vssd_config), ckpt=args.vssd_ckpt)

    if os.path.exists(args.load_path):
        checkpoint = torch.load(args.load_path, map_location='cpu')
        model.load_state_dict(checkpoint, strict=True)
        print("load %s finish" % (os.path.basename(args.load_path)))
    else:
        print("%s not exist" % args.load_path)
        sys.exit()

    model.eval()

    def _const_i64(g, vals):
        if isinstance(vals, int):
            vals = [vals]
        return g.op("Constant", value_t=torch.tensor(vals, dtype=torch.int64))

    def _gather_dim(g, x, dim):
        shape = g.op("Shape", x)  # int64 [4]
        return g.op("Gather", shape, _const_i64(g, dim), axis_i=0)  # int64 [1]

    def _ceil_div(g, a, b):
        # ceil(a/b) for positive int64: (a + b - 1) // b
        return g.op("Div", g.op("Add", a, g.op("Sub", b, _const_i64(g, 1))), b)

    def adaptive_avg_pool2d_symbolic(g, x, output_size):
        os = symbolic_helper._get_const(output_size, "is", "output_size")  # e.g. [2,2]
        if not (isinstance(os, (list, tuple)) and len(os) == 2):
            raise RuntimeError(f"adaptive_avg_pool2d: expected [oh, ow], got {os}")
        oh, ow = int(os[0]), int(os[1])

        # (1,1) case: global average pooling
        if oh == 1 and ow == 1:
            return g.op("ReduceMean", x, axes_i=[2, 3], keepdims_i=1)

        H = _gather_dim(g, x, 2)         # int64 [1]
        W = _gather_dim(g, x, 3)         # int64 [1]
        OH = _const_i64(g, oh)           # int64 [1]
        OW = _const_i64(g, ow)           # int64 [1]
        axes_hw = _const_i64(g, [2, 3])  # int64 [2]

        rows = []
        for i in range(oh):
            i0 = _const_i64(g, i)
            i1 = _const_i64(g, i + 1)

            sh = g.op("Div", g.op("Mul", i0, H), OH)                 # floor(i*H/oh)
            eh = _ceil_div(g, g.op("Mul", i1, H), OH)                # ceil((i+1)*H/oh)

            cols = []
            for j in range(ow):
                j0 = _const_i64(g, j)
                j1 = _const_i64(g, j + 1)

                sw = g.op("Div", g.op("Mul", j0, W), OW)             # floor(j*W/ow)
                ew = _ceil_div(g, g.op("Mul", j1, W), OW)            # ceil((j+1)*W/ow)

                starts = g.op("Concat", sh, sw, axis_i=0)            # int64 [2]
                ends   = g.op("Concat", eh, ew, axis_i=0)            # int64 [2]

                patch = g.op("Slice", x, starts, ends, axes_hw)      # [N,C,?,?]
                pooled = g.op("ReduceMean", patch, axes_i=[2, 3], keepdims_i=0)  # [N,C]
                pooled = g.op("Unsqueeze", pooled, _const_i64(g, [2, 3]))
                cols.append(pooled)

            row = cols[0]
            for t in cols[1:]:
                row = g.op("Concat", row, t, axis_i=3)               # [N,C,1,ow]
            rows.append(row)

        out = rows[0]
        for t in rows[1:]:
            out = g.op("Concat", out, t, axis_i=2)                   # [N,C,oh,ow]
        return out

    register_custom_op_symbolic("aten::adaptive_avg_pool2d", adaptive_avg_pool2d_symbolic, 13)

    batch_size = 1
    dummy_input = torch.randn(batch_size, 3, args.image_size, args.image_size, requires_grad=True) 
    
    #out_cls, out_seg, loss = model(dummy_input)
    
    torch.onnx.export(model,
                        dummy_input,
                        onnx_file_name,
                        opset_version=17,
                        export_params=True,
                        do_constant_folding=True,
                        input_names = ['input'],
                        output_names = ['output_cls', 'output_seg', 'output_loss'],
                        dynamic_axes={'input' : {0 : 'batch_size'},    
                                        'output_cls' : {0 : 'batch_size'},
                                        'output_seg' : {0 : 'batch_size'},
                                        'output_loss' : {0 : 'batch_size'}
                                        })
