package hearth.minecraft.mixins;

import hearth.minecraft.HearthClient;
import net.minecraft.client.MinecraftClient;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin(MinecraftClient.class)
abstract class LearnerClockMixin {
    @Inject(method = "getTargetMillisPerTick", at = @At("RETURN"), cancellable = true)
    private void hearth$followServerClock(float normalTick, CallbackInfoReturnable<Float> result) {
        if (!HearthClient.accelerateClock()) return;
        MinecraftClient client = (MinecraftClient)(Object)this;
        if (client.world == null || !client.world.getTickManager().shouldTick()) return;
        float serverTick = client.world.getTickManager().getMillisPerTick();
        if (serverTick < normalTick) result.setReturnValue(Math.max(12.5f, serverTick));
    }
}
