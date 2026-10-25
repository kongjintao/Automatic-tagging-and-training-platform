<template>
  <el-collapse>
    <el-collapse-item title="训练指标选择" name="metrics">
      <el-checkbox-group v-model="selected">
        <div class="grid">
          <el-checkbox v-for="metric in metrics" :key="metric" :label="metric">
            {{ metric }}
          </el-checkbox>
        </div>
      </el-checkbox-group>
    </el-collapse-item>
  </el-collapse>
</template>

<script setup lang="ts">
const selected = defineModel<string[]>({ default: [] })

defineProps<{
  metrics: string[]
}>()
</script>
