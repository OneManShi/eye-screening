<script setup>
import { onMounted, ref } from 'vue'
import { getConfig } from './api'
import SingleDetect from './components/SingleDetect.vue'
import BatchDetect from './components/BatchDetect.vue'

const tab = ref('batch')
const config = ref(null)

onMounted(async () => {
  try {
    config.value = await getConfig()
  } catch (e) {
    console.error('加载配置失败', e)
  }
})
</script>

<template>
  <div class="container">
    <header class="header">
      <h1>📷 夏令营照片闭眼批量初筛</h1>
      <p>程序直接给结论，只把拿不准的留给人 —— 确定闭眼直接排除，疑似闭眼才需要人工复核。</p>
    </header>

    <nav class="tabs">
      <button :class="{ active: tab === 'batch' }" @click="tab = 'batch'">批量检测（文件夹）</button>
      <button :class="{ active: tab === 'single' }" @click="tab = 'single'">单张检测</button>
    </nav>

    <BatchDetect v-if="config" v-show="tab === 'batch'" :config="config" />
    <SingleDetect v-if="config" v-show="tab === 'single'" :config="config" />

    <details class="help">
      <summary>📖 什么算"闭眼"？（判定标准与阈值调法）</summary>
      <div class="body">
        <p>
          <b>🔴 确定闭眼</b>：有人 EAR &lt; 0.12 或眨眼系数 &gt; 0.80，闭得毫无悬念 → 直接排除，不用看；<br />
          <b>🟠 疑似闭眼</b>：有人介于"确定闭"和阈值之间（轻度眯眼、眨眼边缘）→ 只有这部分需要人工复核；<br />
          <b>🟢 正常</b>：所有人睁眼。
        </p>
        <p>
          <b>判定链</b>：单只眼睛 EAR &lt; 阈值（默认 0.19）或眨眼系数 &gt; 0.55 即算闭；
          一个人任意一只眼闭即算闭眼；一张照片任意一人闭眼即标记。
          EAR（眼睛纵横比）= 眼睛开合高度 ÷ 眼睛宽度，与人脸大小无关：正常睁眼约 0.25~0.35，完全闭眼 &lt; 0.10。
        </p>
        <p>
          <b>标"不确定"而不硬判</b>：后脑勺/低头只见头顶、侧脸太大、人脸太小、眼部被遮挡 ——
          这些看不到眼睛，默认不拉黑整张照片，开"严格模式"后进复核队列。
        </p>
        <p><b>阈值调法</b>：漏报（闭眼没筛出）→ 调大如 0.21；复核量太大 → 调小如 0.16。</p>
      </div>
    </details>

    <footer class="footer" v-if="config">
      检测引擎：{{ config.engine }}　|　本机 CPU {{ config.maxWorkers }} 线程
    </footer>
  </div>
</template>
