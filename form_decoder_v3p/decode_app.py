#!/usr/bin/env python3
"""端到端网页：单词图像 -> 字母形态组成 + Unicode 文字。

启动:  python decode_app.py
访问:  http://127.0.0.1:7862
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, render_template_string, request
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from model import CRNN  # noqa: E402
from model_v2 import CRNNv2  # noqa: E402
from mongolian_forms import tokens_to_text  # noqa: E402
from importlib.util import spec_from_file_location, module_from_spec  # noqa: E402

_spec = spec_from_file_location("dec", ROOT / "scripts" / "13_train_form_decoder.py")
dec = module_from_spec(_spec)
_spec.loader.exec_module(dec)

app = Flask(__name__)
_MODEL = None
_I2T = None

FORM_ZH = {"init": "词首形", "medi": "词中形", "fina": "词尾形", "isol": "独立形"}
CTRL_ZH = {
    "NNBSP": "窄空格（格界）", "MVS": "元音分隔符（分写）",
    "SPACE": "词界空格", "PUNCT": "标点",
}


def load_model():
    global _MODEL, _I2T
    if _MODEL is not None:
        return
    ck = ROOT / "outputs" / "form_decoder_v3p" / "best.pt"
    if not ck.exists():
        ck = ROOT / "outputs" / "form_decoder_v3" / "best.pt"
    if not ck.exists():
        ck = ROOT / "outputs" / "form_decoder" / "last.pt"
    if not ck.exists():
        raise RuntimeError(f"模型不存在: {ck}")
    state = torch.load(ck, map_location="cpu", weights_only=False)
    global _IMG_H
    _IMG_H = int(state.get("img_h", 56))
    t2i = state["t2i"]
    _I2T = {int(i): t for t, i in t2i.items()}
    arch = CRNNv2 if "cnn.0.bias" in state["model"] else CRNN
    _MODEL = arch(len(t2i) + 1, img_h=_IMG_H)
    _MODEL.load_state_dict(state["model"])
    _MODEL.eval()


_IMG_H = 56


def preprocess(im, img_h=None):
    img_h = img_h or _IMG_H
    im = im.convert("L")
    if im.height > im.width:
        im = im.rotate(90, expand=True)
    a = np.asarray(im, dtype=np.float32) / 255.0
    if a.shape[0] > img_h:
        ratio = img_h / a.shape[0]
        im = im.resize((max(1, int(im.width * ratio)), img_h), Image.LANCZOS)
        a = np.asarray(im, dtype=np.float32) / 255.0
    if a.shape[0] < img_h:
        pad = img_h - a.shape[0]
        top = pad // 2      # 居中补白：与 v3 训练一致
        a = np.pad(a, ((top, pad - top), (0, 0)), constant_values=1.0)
    return torch.from_numpy(a[None, ...]).contiguous().unsqueeze(0)


def token_info(tok):
    """把 token 拆成展示用结构。"""
    if tok.startswith("<"):
        if tok.startswith("<PUNCT:") or tok.startswith("<FVS:"):
            name = "标点" if "PUNCT" in tok else "变体选择符"
            return {"type": "control", "name": name, "token": tok}
        key = tok.strip("<>")
        return {"type": "control", "name": CTRL_ZH.get(key, key), "token": tok}
    parts = tok.split(".")
    cp = parts[0].replace("U+", "")
    form = parts[1] if len(parts) > 1 else "?"
    info = {
        "type": "letter",
        "char": chr(int(cp, 16)),
        "codepoint": f"U+{cp}",
        "form": form,
        "form_zh": FORM_ZH.get(form, form),
        "token": tok,
    }
    if "suffix" in parts:
        info["suffix"] = True
    if "premvs" in parts:
        info["premvs"] = True
    return info


HTML = r"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>蒙古文单词识别 · 形态组成 + 文字</title>
<style>
:root{--bg:#060a08;--card:rgba(11,20,15,.82);--line:rgba(255,255,255,.13);--ink:#edf3ec;--muted:#94aa9c;--accent:#4ec98a}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);color-scheme:dark;
font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif}
.wrap{max-width:1040px;margin:0 auto;padding:28px 18px 60px}
h1{font-size:23px;margin:0 0 5px}.sub{color:var(--muted);font-size:13px;margin-bottom:20px;line-height:1.7}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px;margin-bottom:16px}
h2{font-size:16px;margin:0 0 12px}
.drop{border:2px dashed rgba(78,201,138,.35);border-radius:10px;padding:26px;text-align:center;cursor:pointer;background:rgba(255,255,255,.03)}
.btn{background:var(--accent);color:#fff;border:0;border-radius:8px;padding:9px 18px;
font-size:14px;cursor:pointer;font-weight:600;margin-top:12px}
.btn:disabled{opacity:.5}.btn2{background:rgba(255,255,255,.12)}
.row{display:flex;gap:20px;flex-wrap:wrap;margin-top:14px}
.preview img{max-width:200px;max-height:200px;border:1px solid var(--line);border-radius:8px}
.res{flex:1;min-width:300px}
.word{font-family:"Mongolian Baiti",serif;font-size:30px;background:rgba(255,255,255,.04);
border:1px solid var(--line);border-radius:8px;padding:14px;min-height:200px;
max-height:460px;overflow-x:auto;writing-mode:vertical-lr;line-height:1.5}
.tokens{margin-top:14px;line-height:2.6}
.tok{display:inline-flex;flex-direction:column;align-items:center;margin:0 4px;padding:5px 8px;
border:1px solid var(--line);border-radius:8px;background:rgba(255,255,255,.05);min-width:52px}
.tok .l{font-family:"Mongolian Baiti",serif;font-size:24px;line-height:1.2;
writing-mode:vertical-lr;}
.tok .f{font-size:11px;color:#a8e0c0}
.tok .c{font-size:11px;color:var(--muted)}
.ctl{display:inline-flex;align-items:center;padding:6px 9px;background:rgba(233,180,76,.14);
border-radius:8px;font-size:12px;margin:0 4px;color:#e9b44c}
.leg{font-size:12px;color:var(--muted);margin-top:10px;line-height:1.8}
.copy{font-size:12px;padding:4px 10px;margin-left:8px}
</style></head><body><div class="wrap">
<h1>蒙古文单词识别</h1>
<div class="sub">上传一个竖排蒙古文单词图像，模型逐位置识别词首/词中/词尾/独立形，
输出形体组成并还原为 Unicode 文字。</div>

<div class="card">
  <div class="drop" id="drop">点击选择或拖入单词图像</div>
  <input type="file" id="file" accept="image/*" style="display:none">
  <button class="btn" id="go" disabled>识别</button>
  <button class="btn btn2" id="sample">用示例图试试</button>
  <div class="row"><div class="preview" id="prev"></div>
    <div class="res">
      <h2>还原文字</h2>
      <div class="word" id="word">等待识别</div>
      <h2 style="margin-top:16px">形态组成</h2>
      <div class="tokens" id="toks"></div>
      <div class="leg" id="leg"></div>
    </div>
  </div>
</div>

<div class="card">
  <h2>说明</h2>
  <div class="leg">
    · 每个字母标注了它在词中的位置形态：词首形 / 词中形 / 词尾形 / 独立形。<br>
    · 窄空格（U+202F）标记格附加成分边界，元音分隔符（U+180E）标记分写词尾，
      二者都会原样保留在还原文字中。<br>
    · 模型在浏览器合成图训练，真实截图准确率会下降。<br>
    · 当前为单行单词识别；整句请先按词裁开。
  </div>
</div>
</div>
<script>
const drop=document.getElementById('drop'),fi=document.getElementById('file'),go=document.getElementById('go');
let cur=null;
function setFile(f){cur=f;document.getElementById('prev').innerHTML='<img src="'+URL.createObjectURL(f)+'">';go.disabled=false;}
drop.onclick=()=>fi.click();fi.onchange=e=>e.target.files[0]&&setFile(e.target.files[0]);
drop.ondragover=e=>e.preventDefault();
drop.ondrop=e=>{e.preventDefault();if(e.dataTransfer.files[0])setFile(e.dataTransfer.files[0]);};
document.getElementById('sample').onclick=async()=>{
  const r=await fetch('/api/sample'); if(!r.ok)return alert('示例图不存在');
  setFile(new File([await r.blob()],'sample.png',{type:'image/png'}));
};
go.onclick=async()=>{
  go.disabled=true;document.getElementById('word').textContent='识别中…';
  const fd=new FormData();fd.append('image',cur);
  try{
    const r=await fetch('/api/decode',{method:'POST',body:fd});const d=await r.json();
    if(!r.ok)throw new Error(d.error);
    const wordEl=document.getElementById('word');
    wordEl.textContent='';
    const span=document.createElement('span');
    span.id='wt'; span.textContent=d.text;
    const btn=document.createElement('button');
    btn.className='copy'; btn.textContent='复制';
    btn.addEventListener('click',function(){
      navigator.clipboard.writeText(span.textContent).then(
        function(){btn.textContent='已复制';setTimeout(function(){btn.textContent='复制';},1200);},
        function(){btn.textContent='复制失败';}
      );
    });
    wordEl.appendChild(span); wordEl.appendChild(btn);
    document.getElementById('toks').innerHTML=d.tokens.map(t=>{
      if(t.type==='control')return '<span class="ctl">'+t.name+'</span>';
      let f=t.form_zh+(t.suffix?'·词缀':'')+(t.premvs?'·分写前':'');
      return '<span class="tok"><span class="l">'+t.char+'</span><span class="f">'+f+'</span></span>';
    }).join('');
    document.getElementById('leg').textContent='共 '+d.letter_count+' 个字母 · '+d.token_count+' 个组成单元';
  }catch(e){document.getElementById('word').textContent='失败：'+e.message;}
  finally{go.disabled=false;}
};
</script></body></html>"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/api/sample")
def api_sample():
    from flask import send_file
    p = ROOT / "data" / "dataset" / "images" / "sample.png"
    if not p.exists():
        return jsonify({"error": "无示例图"}), 404
    return send_file(p, mimetype="image/png")


@app.route("/api/decode", methods=["POST"])
def api_decode():
    if "image" not in request.files:
        return jsonify({"error": "未收到图片"}), 400
    try:
        load_model()
        im = Image.open(io.BytesIO(request.files["image"].read()))
        x = preprocess(im)
        with torch.no_grad():
            logits = _MODEL(x)
        toks = dec.decode(logits[:, 0, :].cpu(), _I2T)
        text = tokens_to_text(toks)
        infos = [token_info(t) for t in toks]
        return jsonify({
            "text": text,
            "tokens": infos,
            "letter_count": sum(1 for i in infos if i["type"] == "letter"),
            "token_count": len(infos),
            "cer": None,
        })
    except Exception as e:
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


if __name__ == "__main__":
    print("端到端识别服务: http://127.0.0.1:7862")
    app.run(host="127.0.0.1", port=7862, debug=False)
