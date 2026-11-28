package hearth.minecraft.mixins;

import hearth.minecraft.HearthClient;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.option.GameOptions;
import net.minecraft.client.render.GameRenderer;
import net.minecraft.client.render.RenderTickCounter;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.Redirect;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(GameRenderer.class)
abstract class LearnerFrameMixin {
    @Redirect(method = "renderHand", at = @At(value = "FIELD", target = "Lnet/minecraft/client/option/GameOptions;hudHidden:Z"))
    private boolean hearth$showHandWithoutHud(GameOptions options) {
        return options.hudHidden && !HearthClient.rendersOwnHand();
    }

    @Inject(method = "render", at = @At("RETURN"))
    private void hearth$observeRenderedImage(RenderTickCounter counter, boolean tick, CallbackInfo callback) {
        HearthClient.rendered(MinecraftClient.getInstance(),counter.getTickDelta(false));
    }
}
