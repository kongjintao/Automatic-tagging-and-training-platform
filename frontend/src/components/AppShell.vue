<template>
  <div class="shell">
    <aside class="sidebar">
      <h1 class="brand">VisionTrain</h1>
      <router-link class="nav-link" to="/">仪表盘</router-link>
      <router-link class="nav-link" to="/projects">项目</router-link>
      <router-link class="nav-link" to="/training/create">创建训练</router-link>
      <router-link class="nav-link" to="/models">模型仓库</router-link>
      <router-link class="nav-link" to="/inference">模型推理</router-link>
      <router-link class="nav-link" to="/agent">Agent</router-link>
    </aside>
    <main class="main">
      <slot />
    </main>
  </div>
</template>
