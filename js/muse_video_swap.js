// [2026-11-10] Muse Video Swap (H3): live preview box on the node, so you can cancel a run that isn't working.
// Fixed height (no measuring, so the node can't grow by itself) and not saved in the workflow.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE = "MuseVideoSwap";
const EVENT = "muse_video_swap_preview";
const BOX_H = 340;

function addBox(node) {
  if (node.__museSwapPreview) return node.__museSwapPreview;
  const box = document.createElement("div");
  box.style.cssText = `height:${BOX_H}px;display:flex;flex-direction:column;gap:4px;background:#0a0a0d;border-radius:6px;padding:4px;box-sizing:border-box;`;
  const label = document.createElement("div");
  label.style.cssText = "font:12px sans-serif;color:#bbb;flex:0 0 auto;";
  label.textContent = "Live preview shows here while it runs. Not swapping? Cancel and try another seed.";
  const img = document.createElement("img");
  img.style.cssText = "flex:1 1 auto;min-height:0;width:100%;object-fit:contain;display:none;";
  box.append(label, img);
  node.addDOMWidget("muse_swap_preview", "muse_swap_preview", box, {
    serialize: false,
    getMinHeight: () => BOX_H,
    getMaxHeight: () => BOX_H,
    getHeight: () => BOX_H,
  });
  node.__museSwapPreview = { label, img };
  return node.__museSwapPreview;
}

function findNode(id) {
  const s = String(id);
  const g = app.graph;
  return g?.getNodeById?.(s) || g?.getNodeById?.(Number(s)) || g?.getNodeById?.(Number(s.split(":").pop())) || null;
}

app.registerExtension({
  name: "MuseCollective.VideoSwapPreview",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE) return;
    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = created?.apply(this, arguments);
      addBox(this);
      return r;
    };
  },
  setup() {
    api.addEventListener(EVENT, (e) => {
      const d = e.detail || {};
      const node = findNode(d.node);
      if (!node || node.comfyClass !== NODE || !d.image) return;
      const p = addBox(node);
      p.img.src = `data:image/webp;base64,${d.image}`;
      p.img.style.display = "block";
      p.label.textContent = `Live preview - step ${d.step} of ${d.total}`;
    });
  },
});
