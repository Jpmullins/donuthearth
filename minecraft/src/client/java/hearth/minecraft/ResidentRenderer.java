package hearth.minecraft;

import net.fabricmc.fabric.api.client.rendering.v1.EntityModelLayerRegistry;
import net.fabricmc.fabric.api.client.rendering.v1.EntityRendererRegistry;
import net.minecraft.client.model.Dilation;
import net.minecraft.client.model.TexturedModelData;
import net.minecraft.client.render.entity.EntityRendererFactory;
import net.minecraft.client.render.entity.MobEntityRenderer;
import net.minecraft.client.render.entity.feature.HeldItemFeatureRenderer;
import net.minecraft.client.render.entity.model.BipedEntityModel;
import net.minecraft.client.render.entity.model.EntityModelLayer;
import net.minecraft.util.Identifier;

/** Render the residents as Hearth's own humanoid cast. */
final class ResidentRenderer extends MobEntityRenderer<HearthResident, BipedEntityModel<HearthResident>> {
    private static final EntityModelLayer LAYER = new EntityModelLayer(Identifier.of("hearth", "resident"), "body");
    private static final Identifier MARA = texture("mara");
    private static final Identifier IONA = texture("iona");
    private static final Identifier NELL = texture("nell");
    private static final Identifier IDRIS = texture("idris");

    private static Identifier texture(String asset) {
        return Identifier.of("hearth", "textures/residents/" + asset + ".png");
    }

    static void register() {
        EntityModelLayerRegistry.registerModelLayer(LAYER,
            () -> TexturedModelData.of(BipedEntityModel.getModelData(Dilation.NONE, 0), 64, 64));
        EntityRendererRegistry.register(HearthResident.TYPE, ResidentRenderer::new);
    }

    private ResidentRenderer(EntityRendererFactory.Context context) {
        super(context, new BipedEntityModel<>(context.getPart(LAYER)), 0.45f);
        addFeature(new HeldItemFeatureRenderer<>(this, context.getHeldItemRenderer()));
    }

    @Override
    public Identifier getTexture(HearthResident resident) {
        return switch (resident.getName().getString()) {
            case "Iona" -> IONA;
            case "Nell" -> NELL;
            case "Idris" -> IDRIS;
            default -> MARA;
        };
    }
}
