package hearth.minecraft.mixins;

import hearth.minecraft.HearthClient;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.render.GameRenderer;
import net.minecraft.client.render.RenderTickCounter;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(GameRenderer.class)
abstract class LearnerFrameMixin {
    @Inject(method = "render", at = @At("RETURN"))
    private void hearth$observeRenderedImage(RenderTickCounter counter, boolean tick, CallbackInfo callback) {
        HearthClient.rendered(MinecraftClient.getInstance(),counter.getTickDelta(false));
    }
}
