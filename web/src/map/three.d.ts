// three.js ships no types of its own. the map uses it untyped rather than add @types/three, which brings six more
// packages (a physics engine among them) for drawing that scene.ts does in one place.
declare module "three";
declare module "three/addons/utils/BufferGeometryUtils.js";
