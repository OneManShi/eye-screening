<script setup>
defineProps({ status: { type: String, required: true } })

const CLASS_MAP = {
  确定闭眼: 'sure',
  疑似闭眼: 'suspect',
  正常: 'normal',
  未检测到人脸: 'noface',
  读取失败: 'failed',
}
</script>

<template>
  <span class="badge" :class="CLASS_MAP[status] || 'noface'">{{ status }}</span>
</template>
