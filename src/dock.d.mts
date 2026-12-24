export type Side = 'left' | 'right' | 'top' | 'bottom';
export type Placement = { dock: Side | null; u: number; v: number };
export type Rect = { x: number; y: number; width: number; height: number };
type Point = { x: number; y: number };
type Area = { width: number; height: number };
export const card: { width: number; rest: number; tab: { width: number; height: number }; radius: number; fillet: number; inset: number };
export const reach: { card: number; pointer: number; release: number };
export function dockFor(pointer: Point, rect: Rect, area: Area, held?: Side | null): Side | null;
export function grabAfter(side: Side, width?: number, height?: number): Point;
export function layout(place: Placement, open: boolean, area: Area, openHeight?: number): Rect & { up: boolean };
export function placeAt(rect: Rect, area: Area, dock?: Side | null): Placement;
export function readPlace(value: unknown): Placement;
export function outline(shape: Rect & { radius?: number; held?: number }, side?: Side | null, fillet?: number): string;
export class Glide<T extends Record<string, number> = { x: number; y: number; width: number; height: number; held: number }> {
  constructor(values: T, stiffness?: number, damping?: number);
  target: T; to(values: Partial<T>, follow?: (keyof T)[]): void; settle(): void; step(seconds: number): boolean; readonly now: T;
}
